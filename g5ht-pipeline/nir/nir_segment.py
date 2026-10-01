# "nir_segment.py"
"""NIR worm segmentation, skeletonization, and eigenworm computation.

Provides a single entry point `process_frames` that takes an H5 path and
returns per-frame tangent angle profiles, PCA eigenworms, scores, per-point
widths, perpendicular intensity profiles, and segmented areas.

Memory-conscious: frames are streamed from the H5 in chunks so the full raw
image stack is never held in RAM, segmentation is z-scored per batch (no
full-stack float32 copies), and the large (N,H,W) mask stack is only retained
if explicitly requested via `keep_seg=True`.
"""

import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='skimage')

import numpy as np
import torch
import h5py
from tqdm import tqdm
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import map_coordinates
from sklearn.decomposition import PCA
from skimage import morphology, measure
from skimage.morphology import skeletonize, reconstruction
import networkx as nx

import nir.nir_utils as nru
from segment.unet_model import UNet2D

import cv2
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, remove_small_holes
from scipy.signal import savgol_filter

import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(weights_path, cuda_device=0):
    """Load UNet2D segmentation model and return (model, device)."""
    device = torch.device(f'cuda:{cuda_device}' if torch.cuda.is_available() else 'cpu')
    model = UNet2D(n_ch_in=1, n_class=1, n_feature=16, bilinear=False).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


# ---------------------------------------------------------------------------
# Frame counting (avoid loading the whole stack just to learn N)
# ---------------------------------------------------------------------------

def count_nir_frames(h5_path):
    """Return the number of NIR frames without loading pixel data.

    Inspects the H5 file and picks the largest 3D dataset (frames, H, W).
    Adjust the dataset selection here if your layout differs.
    """
    best_n = None
    with h5py.File(h5_path, 'r') as f:
        def _visit(name, obj):
            nonlocal best_n
            if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                n = obj.shape[0]
                if best_n is None or n > best_n:
                    best_n = n
        f.visititems(_visit)
    if best_n is None:
        raise ValueError(f"Could not find a 3D image dataset in {h5_path}")
    return best_n


# ---------------------------------------------------------------------------
# Refinement functions
# ---------------------------------------------------------------------------

def hysteresis_refine(probs, 
                      low=0.005, 
                      high=0.5, 
                      close_size=10,
                      min_object_size=200,
                      max_hole_size=500,
                      erode_iterations=1):
    """
    Refine UNet probability map using hysteresis thresholding.
    
    Parameters
    ----------
    probs : (H, W) probability map from UNet
    low : float, low threshold for region growing (bridges gaps)
    high : float, high threshold for confident seeds
    close_size : int, morphological closing kernel to bridge thin gaps (should be odd)
    min_object_size : int, remove smaller disconnected blobs
    max_hole_size : int, fill holes up to this size
    
    Returns
    -------
    mask : (H, W) bool refined mask
    """
    # Ensure close_size is int and odd
    close_size = int(close_size)
    if close_size % 2 == 0:
        close_size += 1
    
    # Core hysteresis: grow from high-confidence seeds through low-confidence regions
    mask = apply_hysteresis_threshold(probs, low, high)
    
    # Bridge any remaining thin gaps along the body
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = mask.astype(bool)
    
    # Fill internal holes
    mask = remove_small_holes(mask, max_size=max_hole_size)
    
    # Remove any small disconnected noise blobs - CHANGED: min_size → max_size
    mask = remove_small_objects(mask, max_size=min_object_size)

    # Erode to get back to normal size
    if erode_iterations > 0:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.erode(mask.astype(np.uint8), erode_kernel, iterations=erode_iterations)
        mask = mask.astype(bool)

    return mask

def smooth_skeleton_savgol(coords, window_length=31, polyorder=3):
    """
    Smooth skeleton coordinates using Savitzky-Golay filter.
    Preserves sharp features better than spline smoothing.
    
    Parameters
    ----------
    coords : (M, 2) array of (row, col) skeleton points
    window_length : int, must be odd, ~5-31 depending on noise level
    polyorder : int, polynomial order, usually 2-3
    
    Returns
    -------
    coords_smooth : (M, 2) smoothed coordinates
    """
    if coords is None or len(coords) < 4:
        return coords
    
    # Ensure window_length is odd and doesn't exceed skeleton length
    if len(coords) < window_length:
        window_length = len(coords) - (1 if len(coords) % 2 == 0 else 2)
    if window_length < 3:
        return coords
    
    coords_smooth = coords.copy().astype(np.float32)
    coords_smooth[:, 0] = savgol_filter(coords[:, 0], window_length, polyorder, mode='nearest')
    coords_smooth[:, 1] = savgol_filter(coords[:, 1], window_length, polyorder, mode='nearest')
    return coords_smooth


# ---------------------------------------------------------------------------
# Segmentation (low memory: per-batch z-score, no full-stack float copies)
# ---------------------------------------------------------------------------

def segment_frames(model, device, images, segmentation_threshold=0.5, 
                   batch_size=32, hyst_refine=False,
                   hyst_low=0.005, hyst_high=0.5, hyst_close_size=10):
    """Segment a stack (or chunk) of NIR images.

    Per-frame z-score normalisation is done one batch at a time, so peak host
    memory is (uint8 input) + (one float32 batch), rather than several full
    float32 copies of the whole stack.

    Parameters
    ----------
    model : UNet2D model (eval mode).
    device : torch.device.
    images : (N, H, W) uint8 array of NIR frames.
    segmentation_threshold : float, threshold for binary mask if not using hysteresis.
    batch_size : int, inference batch size.
    hyst_refine : bool, if True use hysteresis thresholding instead of simple threshold.
    hyst_low : float, low threshold for hysteresis.
    hyst_high : float, high threshold for hysteresis.
    hyst_close_size : int, closing kernel size for hysteresis refinement.

    Returns
    -------
    seg : (N, H, W) uint8 binary masks.
    prob : (N, H, W) float probabilities.
    """
    n = len(images)
    H, W = images.shape[1], images.shape[2]
    seg = np.zeros((n, H, W), dtype=np.uint8)
    proba = np.zeros((n, H, W), dtype=np.float32)

    for i in range(0, n, batch_size):
        batch_end = min(i + batch_size, n)
        batch = images[i:batch_end].astype(np.float32)  # only this chunk
        
        # Per-batch z-score normalization
        means = batch.mean(axis=(1, 2), keepdims=True)
        stds = batch.std(axis=(1, 2), keepdims=True) + 1e-8
        batch = (batch - means) / stds

        tensor_in = torch.from_numpy(batch).unsqueeze(1).to(device)  # (B,1,H,W)
        with torch.no_grad():
            logits = model(tensor_in)
            prob = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        
        # Store probabilities
        proba[i:batch_end] = prob
        
        # Apply thresholding
        if hyst_refine:
            # Apply hysteresis refinement per frame
            for j, prob_frame in enumerate(prob):
                seg[i + j] = hysteresis_refine(
                    prob_frame,
                    low=hyst_low,
                    high=hyst_high,
                    close_size=hyst_close_size
                ).astype(np.uint8)
        else:
            # Simple thresholding
            seg[i:batch_end] = (prob > segmentation_threshold).astype(np.uint8)
        
        del tensor_in, logits, prob, batch

    return seg, proba


# ---------------------------------------------------------------------------
# Skeleton extraction (reuses graph-based approach from spline.py)
# ---------------------------------------------------------------------------

def _make_graph(ske):
    """Build a graph from skeleton coordinates."""
    G = nx.Graph()
    rows, cols = np.where(ske)
    for r, c in zip(rows.tolist(), cols.tolist()):
        G.add_node((r, c))
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1),
                        (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ske.shape[0] and 0 <= nc < ske.shape[1] and ske[nr, nc]:
                G.add_edge((r, c), (nr, nc))
    return G


def _get_largest_path(G):
    """Find the longest simple path in the skeleton graph."""
    # Find all nodes with degree 1 (endpoints) in the ORIGINAL skeleton
    endpoints = [n for n, d in G.degree() if d == 1]
    
    if len(endpoints) < 2:
        # Fallback: no clear endpoints, return all nodes
        return list(G.nodes())
    
    # Try all pairs of endpoints and find the longest path between them
    longest_path = []
    for start in endpoints:
        for end in endpoints:
            if start != end:
                try:
                    path = nx.shortest_path(G, start, end)
                    if len(path) > len(longest_path):
                        longest_path = path
                except nx.NetworkXNoPath:
                    continue
    
    return longest_path if longest_path else list(G.nodes())


def clean_mask(seg_frame):
    """Clean a raw binary mask: remove small objects, fill small holes, and
    keep only the largest connected component (the worm).

    Returns a bool (H, W) array. Returns an all-False array if the mask is empty.
    """
    cleaned = morphology.remove_small_objects(seg_frame.astype(bool), max_size=100)
    cleaned = morphology.remove_small_holes(cleaned, max_size=100)

    # Keep only the largest connected component.
    labels = measure.label(cleaned, connectivity=2)
    if labels.max() == 0:
        return np.zeros_like(cleaned, dtype=bool)  # nothing left
    counts = np.bincount(labels.ravel())
    counts[0] = 0  # ignore background
    largest_label = counts.argmax()
    cleaned = labels == largest_label

    # fill any holes
    seed = np.copy(cleaned)
    seed[1:-1, 1:-1] = cleaned.max()
    mask = cleaned
    filled = reconstruction(seed, mask, method='erosion')

    return filled


def extract_skeleton(cleaned):
    """Extract ordered skeleton coordinates from a cleaned binary mask.

    Parameters
    ----------
    cleaned : (H, W) cleaned bool mask (output of `clean_mask`).

    Returns
    -------
    coords : (M, 2) array of (row, col) ordered head-to-tail, or None if failed.
    """
    ske = skeletonize(cleaned)
    G = _make_graph(ske)
    nodes = _get_largest_path(G)
    if len(nodes) < 10:
        return None
    return np.array(nodes)  # (M, 2) in (row, col)


# ---------------------------------------------------------------------------
# Spline resampling & angle computation
# ---------------------------------------------------------------------------

def resample_skeleton(coords, n_points):
    """Resample ordered skeleton to n_points equally spaced along arc length.

    Parameters
    ----------
    coords : (M, 2) array in (row, col).

    Returns
    -------
    resampled : (n_points, 2) array in (row, col), or None if fitting fails.
    """
    if coords is None or len(coords) < 4:
        return None
    r, c = coords[:, 0].astype(float), coords[:, 1].astype(float)
    dists = np.sqrt(np.diff(r) ** 2 + np.diff(c) ** 2)
    cum = np.concatenate(([0], np.cumsum(dists)))
    total = cum[-1]
    if total < 1e-8:
        return None
    try:
        spl_r = UnivariateSpline(cum, r, s=0)
        spl_c = UnivariateSpline(cum, c, s=0)
    except Exception:
        return None
    steps = np.linspace(0, total, n_points)
    return np.column_stack([spl_r(steps), spl_c(steps)])


def compute_tangent_angles(resampled):
    """Compute mean-subtracted unwrapped tangent angle profile.

    Parameters
    ----------
    resampled : (n_points, 2) in (row, col).

    Returns
    -------
    angles : (n_points - 1,) array.
    """
    dr = np.diff(resampled[:, 0])
    dc = np.diff(resampled[:, 1])
    angles = np.arctan2(dc, dr)
    angles = np.unwrap(angles)
    angles -= np.mean(angles)  # mean-subtract to remove global orientation differences

    # Low-pass filter to remove high-frequency noise
    angles = savgol_filter(angles, window_length=11, polyorder=3, mode='nearest')

    return angles


# ---------------------------------------------------------------------------
# Perpendicular widths + intensity profile
# ---------------------------------------------------------------------------

def _march_to_boundary(r0, c0, dr, dc, mask, step, max_dist):
    """March from (r0,c0) along unit direction (dr,dc) until leaving the mask.

    Returns the distance travelled while still inside the mask.
    """
    H, W = mask.shape
    dist = 0.0
    while dist + step <= max_dist:
        r = r0 + dr * (dist + step)
        c = c0 + dc * (dist + step)
        ri, ci = int(round(r)), int(round(c))
        if ri < 0 or ri >= H or ci < 0 or ci >= W or not mask[ri, ci]:
            break
        dist += step
    return dist


def compute_widths_and_intensity(spline, mask, image, step=0.5, max_dist=100.0):
    """Compute per-spline-point widths and perpendicular intensity profile.

    For each point on the spline, the local tangent is computed directly from
    the spline geometry, the perpendicular (normal) direction is found, and the
    mask boundary is located on both sides by marching outward. The image
    intensity is then sampled (bilinearly) along that perpendicular chord and
    averaged, yielding one intensity value per spline point.

    Parameters
    ----------
    spline : (n_points, 2) array in (row, col).
    mask : (H, W) binary mask (this frame).
    image : (H, W) intensity image (this frame). Use raw NIR, not normalised.
    step : marching step size in pixels.
    max_dist : maximum half-width to search (pixels).

    Returns
    -------
    dict with keys:
        'widths'      : (n_points,) full width across the mask at each point.
        'normals'     : (n_points, 2) unit normal vectors (row, col) for plotting.
        'endpoints'   : (n_points, 2, 2) boundary endpoints, [:,0]=+side, [:,1]=-side,
                        each as (row, col), for plotting the perpendicular chords.
        'intensities' : (n_points,) mean intensity along each perpendicular chord.
    """
    n = len(spline)
    image = image.astype(np.float32)

    # Local tangent from spline coordinates (NOT the mean-subtracted angle profile).
    dr = np.gradient(spline[:, 0])
    dc = np.gradient(spline[:, 1])
    tnorm = np.hypot(dr, dc) + 1e-8
    tr, tc = dr / tnorm, dc / tnorm          # unit tangent
    nr, nc = -tc, tr                          # unit normal (perpendicular)

    widths = np.zeros(n)
    intensities = np.full(n, np.nan)
    normals = np.column_stack([nr, nc])
    endpoints = np.zeros((n, 2, 2))

    for i in range(n):
        r0, c0 = spline[i]

        d_plus = _march_to_boundary(r0, c0, nr[i], nc[i], mask, step, max_dist)
        d_minus = _march_to_boundary(r0, c0, -nr[i], -nc[i], mask, step, max_dist)

        widths[i] = d_plus + d_minus

        p_plus = (r0 + nr[i] * d_plus, c0 + nc[i] * d_plus)
        p_minus = (r0 - nr[i] * d_minus, c0 - nc[i] * d_minus)
        endpoints[i, 0] = p_plus
        endpoints[i, 1] = p_minus

        # Sample intensity along the perpendicular chord (bilinear interpolation).
        n_samples = max(int(round(widths[i] / step)), 1)
        rr = np.linspace(p_minus[0], p_plus[0], n_samples)
        cc = np.linspace(p_minus[1], p_plus[1], n_samples)
        vals = map_coordinates(image, np.vstack([rr, cc]), order=1, mode='nearest')
        intensities[i] = np.median(vals)

    return {
        'widths': widths,
        'normals': normals,
        'endpoints': endpoints,
        'intensities': intensities,
    }


# ---------------------------------------------------------------------------
# Per-frame worker (shared by the chunked pipeline)
# ---------------------------------------------------------------------------

def _process_single_frame(seg_frame, image, n_spline_points,
                          width_step, width_max_dist,
                          smooth_skeleton=False,
                          savgol_window=31, savgol_polyorder=3):
    """Process one frame's raw mask + image into the small per-frame outputs.

    Parameters
    ----------
    seg_frame : (H, W) uint8 binary segmentation mask
    image : (H, W) uint8 raw image
    n_spline_points : int, number of points to resample skeleton to
    width_step : float, step size for width marching
    width_max_dist : float, max distance for width marching
    smooth_skeleton : bool, if True apply Savitzky-Golay smoothing to skeleton
    savgol_window : int, Savitzky-Golay window length
    savgol_polyorder : int, Savitzky-Golay polynomial order

    Returns
    -------
    dict with keys: area, skeleton, spline, angles, widths, normals,
    endpoints, intensities, valid.
    """
    out = {
        'area': 0.0, 'skeleton': None, 'spline': None, 'angles': None,
        'widths': None, 'normals': None, 'endpoints': None,
        'intensities': None, 'valid': False,
    }

    cleaned = clean_mask(seg_frame)
    out['area'] = float(cleaned.sum())

    skel = extract_skeleton(cleaned)
    out['skeleton'] = skel
    if skel is None:
        return out

    # Apply skeleton smoothing if requested
    if smooth_skeleton and skel is not None:
        skel = smooth_skeleton_savgol(skel, window_length=savgol_window, 
                                      polyorder=savgol_polyorder)

    rs = resample_skeleton(skel, n_spline_points)  # spline is just resampled skeleton
    out['spline'] = rs
    if rs is None:
        return out

    out['angles'] = compute_tangent_angles(rs)

    wi = compute_widths_and_intensity(
        rs, cleaned, image, step=width_step, max_dist=width_max_dist,
    )
    out['widths'] = wi['widths']
    out['normals'] = wi['normals']
    out['endpoints'] = wi['endpoints']
    out['intensities'] = wi['intensities']
    out['valid'] = True
    return out


# ---------------------------------------------------------------------------
# GPU version of the code above related to width and process_single_frame
# ---------------------------------------------------------------------------
# =========================================================================
# OPTIMIZED: Vectorized width/intensity computation (GPU-accelerated)
# =========================================================================

def _march_to_boundary_vectorized(spline, mask, normal, step=0.5, max_dist=100.0):
    """Vectorized boundary marching for ALL spline points at once.
    
    Parameters
    ----------
    spline : (n_points, 2) array in (row, col)
    mask : (H, W) binary mask
    normal : (n_points, 2) unit normal vectors
    step : float, marching step size
    max_dist : float, max distance to search
    
    Returns
    -------
    distances : (n_points, 2) array, [d_plus, d_minus] for each point
    """
    n_points = len(spline)
    distances = np.zeros((n_points, 2), dtype=np.float32)
    H, W = mask.shape
    
    # For each spline point, march in both +/- normal directions
    for i in range(n_points):
        r0, c0 = spline[i]
        nr, nc = normal[i]
        
        # March in +direction
        d_plus = 0.0
        while d_plus + step <= max_dist:
            r = r0 + nr * (d_plus + step)
            c = c0 + nc * (d_plus + step)
            ri, ci = int(round(r)), int(round(c))
            if ri < 0 or ri >= H or ci < 0 or ci >= W or not mask[ri, ci]:
                break
            d_plus += step
        distances[i, 0] = d_plus
        
        # March in -direction
        d_minus = 0.0
        while d_minus + step <= max_dist:
            r = r0 - nr * (d_minus + step)
            c = c0 - nc * (d_minus + step)
            ri, ci = int(round(r)), int(round(c))
            if ri < 0 or ri >= H or ci < 0 or ci >= W or not mask[ri, ci]:
                break
            d_minus += step
        distances[i, 1] = d_minus
    
    return distances


def compute_widths_and_intensity_gpu(spline, mask, image, device='cpu',
                                      step=0.5, max_dist=100.0):
    """GPU-accelerated intensity sampling + vectorized width computation.
    
    Parameters
    ----------
    spline : (n_points, 2) array in (row, col)
    mask : (H, W) binary mask
    image : (H, W) intensity image (uint8)
    device : torch.device or str ('cpu' or 'cuda:X')
    step : float, marching step size
    max_dist : float, max half-width
    
    Returns
    -------
    dict with 'widths', 'normals', 'endpoints', 'intensities'
    """
    n = len(spline)
    image_float = image.astype(np.float32)
    
    # Local tangent from spline
    dr = np.gradient(spline[:, 0])
    dc = np.gradient(spline[:, 1])
    tnorm = np.hypot(dr, dc) + 1e-8
    tr, tc = dr / tnorm, dc / tnorm
    nr, nc = -tc, tr  # unit normal
    normal = np.column_stack([nr, nc])
    
    # Vectorized boundary marching (still CPU, but fast)
    distances = _march_to_boundary_vectorized(spline, mask, normal, step, max_dist)
    d_plus = distances[:, 0]
    d_minus = distances[:, 1]
    widths = d_plus + d_minus
    
    # Compute endpoints
    p_plus = spline + normal * d_plus[:, np.newaxis]
    p_minus = spline - normal * d_minus[:, np.newaxis]
    endpoints = np.stack([p_plus, p_minus], axis=1)
    
    # ========== GPU ACCELERATION: Bilinear sampling ==========
    # Prepare chord endpoints for GPU interpolation
    n_samples_per_chord = max(int(np.median(widths) / step), 5)
    n_samples_per_chord = min(n_samples_per_chord, 100)  # cap at 100 samples per chord
    
    # Create all sample points as a single batch
    all_rows = []
    all_cols = []
    chord_lens = []
    
    for i in range(n):
        chord_len = np.sqrt((p_plus[i, 0] - p_minus[i, 0])**2 + 
                            (p_plus[i, 1] - p_minus[i, 1])**2)
        n_samp = max(int(round(chord_len / step)), 1)
        
        rr = np.linspace(p_minus[i, 0], p_plus[i, 0], n_samp)
        cc = np.linspace(p_minus[i, 1], p_plus[i, 1], n_samp)
        all_rows.append(rr)
        all_cols.append(cc)
        chord_lens.append(n_samp)
    
    # Convert to tensors on GPU
    image_tensor = torch.from_numpy(image_float).float().to(device).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    H, W = image.shape
    
    intensities = np.full(n, np.nan, dtype=np.float32)
    
    # Sample each chord (could batch further if memory allows)
    for i in range(n):
        rr = all_rows[i]
        cc = all_cols[i]
        
        # Normalize coordinates to [-1, 1] for grid_sample
        # grid_sample expects (x, y) = (col, row) normalized to [-1, 1]
        cc_norm = 2.0 * cc / (W - 1) - 1.0
        rr_norm = 2.0 * rr / (H - 1) - 1.0
        
        grid = torch.stack([
            torch.from_numpy(cc_norm).float().to(device),
            torch.from_numpy(rr_norm).float().to(device)
        ], dim=-1).unsqueeze(0).unsqueeze(0)  # (1, 1, N_samp, 2)
        
        # Bilinear interpolation on GPU
        sampled = F.grid_sample(image_tensor, grid, mode='bilinear', 
                               padding_mode='border', align_corners=True)  # (1, 1, 1, N_samp)
        vals = sampled[0, 0, 0].cpu().numpy()
        
        intensities[i] = np.median(vals)
    
    return {
        'widths': widths,
        'normals': normal,
        'endpoints': endpoints,
        'intensities': intensities,
    }


# =========================================================================
# OPTIMIZED: Main per-frame worker with GPU option
# =========================================================================

def _process_single_frame_optimized(seg_frame, image, n_spline_points,
                                     width_step, width_max_dist,
                                     device='cpu',
                                     smooth_skeleton=True,
                                     savgol_window=31, savgol_polyorder=3):
    """Optimized version with GPU-accelerated intensity sampling.
    
    Parameters
    ----------
    seg_frame : (H, W) uint8 binary segmentation mask
    image : (H, W) uint8 raw image
    n_spline_points : int
    width_step : float
    width_max_dist : float
    device : torch.device or str, e.g., 'cuda:0' or 'cpu'
    smooth_skeleton : bool
    savgol_window : int
    savgol_polyorder : int
    
    Returns
    -------
    dict with frame results
    """
    out = {
        'area': 0.0, 'skeleton': None, 'spline': None, 'angles': None,
        'widths': None, 'normals': None, 'endpoints': None,
        'intensities': None, 'valid': False,
    }

    cleaned = clean_mask(seg_frame)
    out['area'] = float(cleaned.sum())

    skel = extract_skeleton(cleaned)
    out['skeleton'] = skel
    if skel is None:
        return out

    if smooth_skeleton and skel is not None:
        skel = smooth_skeleton_savgol(skel, window_length=savgol_window, 
                                      polyorder=savgol_polyorder)

    rs = resample_skeleton(skel, n_spline_points)
    out['spline'] = rs
    if rs is None:
        return out

    out['angles'] = compute_tangent_angles(rs)

    # Use GPU-accelerated intensity computation
    wi = compute_widths_and_intensity_gpu(
        rs, cleaned, image, device=device,
        step=width_step, max_dist=width_max_dist,
    )
    out['widths'] = wi['widths']
    out['normals'] = wi['normals']
    out['endpoints'] = wi['endpoints']
    out['intensities'] = wi['intensities']
    out['valid'] = True
    return out

# ---------------------------------------------------------------------------
# Main pipeline (chunked / streaming)
# ---------------------------------------------------------------------------

def process_frames(h5_path, weights_path, n_spline_points,
                       frames=None, n_pcs=4, cuda_device=0,
                       width_step=0.5, width_max_dist=100.0,
                       segmentation_threshold=0.5,
                       chunk_size=256, batch_size=32,
                       keep_seg=True, keep_proba=False, 
                       hyst_refinement=False,
                       hyst_low=0.005, hyst_high=0.5, hyst_close_size=10,
                       smooth_skeleton=False,
                       savgol_window=31, savgol_polyorder=3,
                       use_gpu_for_widths=True):
    """Full pipeline: segment → skeleton → spline → angles → PCA eigenworms,
    plus per-point widths, perpendicular intensity profiles, and areas.

    Frames are streamed from the H5 in chunks of `chunk_size`, so the full raw
    image stack is never resident in RAM. The large (N,H,W) segmentation stack
    is only accumulated and returned if `keep_seg=True`.

    Parameters
    ----------
    h5_path : str, path to the HDF5 file.
    weights_path : str, path to UNet weights.
    n_spline_points : int, number of points to resample the spline to.
    frames : list of int or None. If None, processes all frames.
    n_pcs : int, number of PCA components (eigenworms) to compute.
    cuda_device : int, CUDA device index.
    width_step : float, marching step size (pixels) for width/intensity computation.
    width_max_dist : float, max half-width searched (pixels) for width/intensity.
    segmentation_threshold : float, threshold for binary mask (if not using hysteresis).
    chunk_size : int, number of frames read from the H5 at a time.
    batch_size : int, model inference batch size within a chunk.
    keep_seg : bool, if True, accumulate and return the full (N,H,W) mask stack.
    keep_proba : bool, if True, accumulate and return the full (N,H,W) probability stack.
    hyst_refinement : bool, if True use hysteresis thresholding with skeleton smoothing.
    hyst_low : float, low threshold for hysteresis refinement.
    hyst_high : float, high threshold for hysteresis refinement.
    hyst_close_size : int, closing kernel size for hysteresis refinement.
    smooth_skeleton : bool, if True apply Savitzky-Golay smoothing to skeleton.
    savgol_window : int, Savitzky-Golay window length for skeleton smoothing.
    savgol_polyorder : int, Savitzky-Golay polynomial order.

    Returns
    -------
    result : dict with keys
        'seg'                : (N, H, W) uint8 masks if keep_seg else None
        'proba'              : (N, H, W) float probabilities if keep_proba else None
        'skeletons'          : list of (M,2) arrays or None per frame
        'splines'            : list of (n_spline_points,2) arrays or None per frame
        'angles'             : list of (n_spline_points-1,) arrays or None per frame
        'widths'             : list of (n_spline_points,) arrays or None per frame
        'normals'            : list of (n_spline_points,2) arrays or None per frame
        'perp_endpoints'     : list of (n_spline_points,2,2) arrays or None per frame
        'intensity_profiles' : list of (n_spline_points,) arrays or None per frame
        'areas'              : (N,) float array of segmented pixel areas
        'angle_matrix'       : (N_valid, n_spline_points-1) matrix of valid angles
        'valid_mask'         : (N,) bool array
        'pca'                : fitted PCA object or None
        'pca_scores'         : (N_valid, n_pcs) PCA scores
        'eigenworms'         : (n_pcs, n_spline_points-1) eigenworm components
        'explained_var'      : (n_pcs,) explained variance ratio
        'frame_indices'      : list of int, the frame indices processed
    """
    print(f"\n{'='*80}")
    print(f"Segment + Spline: {h5_path}")
    print(f"{'='*80}\n")

    # Resolve which frames to process WITHOUT loading pixels.
    if frames is None:
        n_total = count_nir_frames(h5_path)
        frame_indices = list(range(n_total))
    else:
        frame_indices = list(frames)
    n = len(frame_indices)

    # Load the model once.
    print(f'Loading model with weights: {weights_path}')
    model, device = load_model(weights_path, cuda_device)
    print(f'Segmenting + Skeletonizing + Spline + Eigenworms: {n} frames on {device} '
          f'(chunk_size={chunk_size}, batch_size={batch_size}, '
          f'keep_seg={keep_seg}, hyst_refinement={hyst_refinement}, '
          f'smooth_skeleton={smooth_skeleton})...')

    # Set up device for width/intensity computation
    if use_gpu_for_widths and torch.cuda.is_available():
        width_device = torch.device(f'cuda:{cuda_device}')
        print(f'Using GPU {cuda_device} for width/intensity sampling')
    else:
        width_device = torch.device('cpu')
        print(f'Using CPU for width/intensity sampling')

    # Preallocate per-frame result containers (all small except optional seg).
    skeletons = [None] * n
    splines = [None] * n
    angles_list = [None] * n
    widths_list = [None] * n
    normals_list = [None] * n
    endpoints_list = [None] * n
    intensity_list = [None] * n
    areas = np.zeros(n, dtype=float)
    valid_mask = np.zeros(n, dtype=bool)

    seg_full = None  # allocated lazily once we know (H, W) if keep_seg
    proba_full = None  # allocated lazily once we know (H, W) if keep_proba

    # Stream over the frame list in chunks.
    for start in tqdm(range(0, n, chunk_size), desc='Chunks'):
        stop = min(start + chunk_size, n)
        chunk_idx = frame_indices[start:stop]

        # Load only this chunk of raw frames.
        images = nru.load_img_nir(h5_path, frames=chunk_idx)
        if images.ndim == 2:
            images = images[np.newaxis]  # single frame → (1,H,W)

        # Segment the chunk (per-batch z-score inside).
        seg_chunk, prob_chunk = segment_frames(
            model, device, images, 
            segmentation_threshold=segmentation_threshold, 
            batch_size=batch_size,
            hyst_refine=hyst_refinement,
            hyst_low=hyst_low,
            hyst_high=hyst_high,
            hyst_close_size=hyst_close_size
        )

        if keep_seg:
            if seg_full is None:
                H, W = seg_chunk.shape[1], seg_chunk.shape[2]
                seg_full = np.zeros((n, H, W), dtype=np.uint8)
            seg_full[start:stop] = seg_chunk

        if keep_proba:
            if proba_full is None:
                H, W = seg_chunk.shape[1], seg_chunk.shape[2]
                proba_full = np.zeros((n, H, W), dtype=np.float32)
            proba_full[start:stop] = prob_chunk

        # Per-frame processing within the chunk.
        for j in range(len(chunk_idx)):
            gi = start + j  # global index into result arrays
            res = _process_single_frame_optimized(
                seg_chunk[j], images[j], n_spline_points,
                width_step, width_max_dist,
                device=width_device,
                smooth_skeleton=smooth_skeleton,
                savgol_window=savgol_window,
                savgol_polyorder=savgol_polyorder
            )
            areas[gi] = res['area']
            skeletons[gi] = res['skeleton']
            splines[gi] = res['spline']
            angles_list[gi] = res['angles']
            widths_list[gi] = res['widths']
            normals_list[gi] = res['normals']
            endpoints_list[gi] = res['endpoints']
            intensity_list[gi] = res['intensities']
            valid_mask[gi] = res['valid']

        # Free chunk-sized buffers before the next iteration.
        del images, seg_chunk

    # PCA on valid angle profiles.
    angle_matrix = np.array([a for a in angles_list if a is not None])
    n_valid = len(angle_matrix)
    print(f'{n_valid}/{n} frames have valid angle profiles.')

    effective_pcs = min(n_pcs, n_valid, angle_matrix.shape[1]) if n_valid > 0 else 0
    if effective_pcs > 0:
        pca = PCA(n_components=effective_pcs)
        pca_scores = pca.fit_transform(angle_matrix)
        eigenworms = pca.components_
        explained_var = pca.explained_variance_ratio_
    else:
        pca = None
        pca_scores = np.empty((0, n_pcs))
        eigenworms = np.empty((0, n_spline_points - 1))
        explained_var = np.empty(0)

    return {
        'seg': seg_full,  # None unless keep_seg=True
        'proba': proba_full,  # None unless keep_proba=True
        'skeletons': skeletons,
        'splines': splines,
        'angles': angles_list,
        'widths': widths_list,
        'normals': normals_list,
        'perp_endpoints': endpoints_list,
        'intensity_profiles': intensity_list,
        'areas': areas,
        'angle_matrix': angle_matrix,
        'valid_mask': valid_mask,
        'pca': pca,
        'pca_scores': pca_scores,
        'eigenworms': eigenworms,
        'explained_var': explained_var,
        'frame_indices': frame_indices,
    }