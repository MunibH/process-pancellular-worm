# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/notebooks/load_utils.py
# Verbatim legacy code; reads processed_data.h5 + metadata.json + roi.tif. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""
load_utils.py — for processed dual-channel ratiometric 5-HT imaging (processed_data.h5 files)

Loads consolidated processed_data.h5 files (produced by quantify_voxels.py),
normalizes the ratiometric signal (R/R0 or R/F20), applies spatial masking, 
and provides general visualization functions.

All frame indices in this module are absolute (i.e. they index directly into the
ratio array from the h5 file). Bad frames are already NaN-filled in the h5.

Flow:
    load_from_h5  →  normalize_ratio  →  preprocess_ratio  →  flatten_and_mask
    →  select_top_n_voxels  →  apply_preprocessing  

Dependencies:
    numpy, h5py, matplotlib, scipy, tifffile
"""

import os
import glob
import json
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List, Any

import h5py
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from plot_utils import pretty_plot


# ============================================================================
# DATA LOADING
# ============================================================================

def load_from_h5(
    input_dir: str,
    h5_glob: str = '*_processed_data.h5',
) -> Dict[str, Any]:
    """Load all datasets from a processed_data.h5 file.

    Parameters
    ----------
    input_dir : str
        Path to the worm data directory.
    h5_glob : str
        Glob pattern to find the h5 file inside *input_dir*.

    Returns
    -------
    dict with keys:
        ratio            (T, Z, H, W) float32 — raw ratiometric signal R = GFP/<RFP>_t.
                         Bad frames are already NaN-filled.
        rfp_mean         (Z, H, W) float32
        gfp_mean         (Z, H, W) float32
        f20              (Z, H, W) float32 — 20th-percentile of R across time.
        baseline         (Z, H, W) float32 or None — mean of R over baseline_window.
        fixed_mask       (H, W) uint8
        time_vec         (T,) float64
        frame_index      (T,) int
        fps              float
        binning_factor   int
        baseline_window  (int, int) or None
        encounter_frame  int or None
        bad_frames       (N,) int
        nframes          int
    """
    matches = sorted(glob.glob(os.path.join(input_dir, h5_glob)))
    if not matches:
        raise FileNotFoundError(
            f"No h5 file matching '{h5_glob}' in {input_dir}"
        )
    h5_path = matches[0]
    print(f"Loading {h5_path}")

    data = {}
    with h5py.File(h5_path, 'r') as f:
        data['ratio'] = f['ratio'][:]
        data['rfp_mean'] = f['rfp_mean'][:]
        data['gfp_mean'] = f['gfp_mean'][:]
        data['f20'] = f['f20'][:]
        data['baseline'] = f['baseline'][:] if 'baseline' in f else None
        data['fixed_mask'] = f['fixed_mask'][:]
        data['time_vec'] = f['time_vec'][:]
        data['frame_index'] = f['frame_index'][:]
        data['fps'] = float(f['fps'][()])
        data['binning_factor'] = int(f['binning_factor'][()])
        data['nframes'] = int(f['nframes'][()])

        bw = f['baseline_window'][:]
        data['baseline_window'] = tuple(bw) if bw[0] != -1 else None

        ef = int(f['encounter_frame'][()])
        data['encounter_frame'] = ef if ef != -1 else None

        data['bad_frames'] = f['bad_frames'][:]

    T, Z, H, W = data['ratio'].shape
    bw_str = data['baseline_window'] if data['baseline_window'] else 'None'
    print(f"  ratio: ({T}, {Z}, {H}, {W}), fps={data['fps']:.4f}")
    print(f"  baseline_window={bw_str}, encounter_frame={data['encounter_frame']}")
    print(f"  bad_frames: {len(data['bad_frames'])} frames")
    return data


def load_metadata(input_dir: str) -> Dict[str, Any]:
    """Load metadata.json and return a dict (with numpy arrays for lists)."""
    meta_path = os.path.join(input_dir, 'metadata.json')
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    meta['bad_frames'] = np.array(meta['bad_frames'], dtype=int)
    meta['frame_index'] = np.array(meta['frame_index'], dtype=int)
    meta['volume_number'] = np.array(meta['volume_number'], dtype=int)
    return meta

def load_roi(input_dir: str) -> np.ndarray:
    """Load roi.tif as a (Z, H, W) uint8 array."""
    import tifffile
    roi_path = os.path.join(input_dir, 'roi.tif')
    if not os.path.exists(roi_path):
        raise FileNotFoundError(f"No roi.tif found in {input_dir}")
    roi = tifffile.imread(roi_path)
    with tifffile.TiffFile(roi_path) as tif:
        labels = np.array(tif.imagej_metadata['Labels'])
    return roi, labels


# ============================================================================
# NORMALIZATION
# ============================================================================

def normalize_ratio(
    ratio: np.ndarray,
    baseline: Optional[np.ndarray] = None,
    f20: Optional[np.ndarray] = None,
    baseline_window: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Normalize the raw ratiometric signal.

    Strategy:
      - If *baseline_window* is set (not None) **and** a *baseline* array is
        provided → ``normalized = ratio / baseline``  (i.e. R / R₀).
      - Otherwise → ``normalized = ratio / f20``  (i.e. R / R₂₀).

    Division-by-zero voxels (denominator == 0) are set to 0.

    Parameters
    ----------
    ratio : (T, Z, H, W) float32
        Raw ratiometric signal from h5.
    baseline : (Z, H, W) float32 or None
        Mean of R over the baseline window (from h5).
    f20 : (Z, H, W) float32 or None
        20th percentile of R across time (always present in h5).
    baseline_window : tuple of int or None
        If set, triggers R/R₀ normalization.

    Returns
    -------
    normalized : (T, Z, H, W) float32
    """
    if baseline_window is not None and baseline is not None:
        denom = baseline
        method = 'R/R0 (baseline mean)'
    elif f20 is not None:
        denom = f20
        method = 'R/F20 (20th percentile)'
    else:
        raise ValueError(
            "Either baseline+baseline_window or f20 must be provided."
        )

    normalized = np.divide(
        ratio,
        denom[np.newaxis, :, :, :],
        out=np.zeros_like(ratio),
        where=denom[np.newaxis, :, :, :] != 0,
    )
    print(f"  Normalization: {method}")
    print(f"  Normalized range: [{np.nanmin(normalized):.3f}, {np.nanmax(normalized):.3f}]")
    return normalized


# ============================================================================
# SPATIAL BINNING
# ============================================================================

def bin_spatial(data: np.ndarray, bin_factor: int) -> np.ndarray:
    """Bin the spatial (H, W) dimensions by *bin_factor* via reshape-mean.

    Supports 2-D (H, W), 3-D (Z, H, W), and 4-D (T, Z, H, W) inputs.
    """
    if bin_factor <= 1:
        return data

    if data.ndim == 4:
        t, z, h, w = data.shape
        hb, wb = h // bin_factor, w // bin_factor
        return (
            data[:, :, :hb * bin_factor, :wb * bin_factor]
            .reshape(t, z, hb, bin_factor, wb, bin_factor)
            .mean(axis=(3, 5))
        )
    elif data.ndim == 3:
        z, h, w = data.shape
        hb, wb = h // bin_factor, w // bin_factor
        return (
            data[:, :hb * bin_factor, :wb * bin_factor]
            .reshape(z, hb, bin_factor, wb, bin_factor)
            .mean(axis=(2, 4))
        )
    elif data.ndim == 2:
        h, w = data.shape
        hb, wb = h // bin_factor, w // bin_factor
        return (
            data[:hb * bin_factor, :wb * bin_factor]
            .reshape(hb, bin_factor, wb, bin_factor)
            .mean(axis=(1, 3))
        )
    else:
        raise ValueError(f"Unsupported ndim={data.ndim}")


# ============================================================================
# PREPROCESSING / MASKING
# ============================================================================

def preprocess_ratio(
    normalized: np.ndarray,
    rfp_mean: np.ndarray,
    fixed_mask: np.ndarray,
    bin_factor: int = 1,
    rfp_thresh: float = 20.0,
    zero_prob_thresh: float = 5.0,
    keep_width: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Apply spatial binning, masking, and quality filtering.

    Parameters
    ----------
    normalized : (T, Z, H, W)
        Already-normalised ratio array.
    rfp_mean : (Z, H, W)
        Time-averaged RFP channel.
    fixed_mask : (H, W)
        2-D binary worm mask.
    bin_factor : int
        Additional spatial binning on top of whatever was used during h5
        creation.  1 = no extra binning.
    rfp_thresh : float
        Minimum RFP intensity for a voxel to be included.
    zero_prob_thresh : float
        Maximum percentage of time a voxel can be exactly zero before it is
        excluded (accounts for registration edge artifacts).
    keep_width : (int, int) or None
        Optional (x_start, x_end) crop in the width dimension.

    Returns
    -------
    dict with keys:
        data          (T, Z, Hb, Wb) — masked, binned ratio
        mask          (Z, Hb, Wb) — boolean mask
        spatial_shape (Z, Hb, Wb) tuple
    """
    data = bin_spatial(normalized, bin_factor)
    rfp = bin_spatial(rfp_mean, bin_factor)
    mask_2d = bin_spatial(fixed_mask.astype(np.float32), bin_factor)

    # Expand 2-D mask to 3-D (Z, H, W)
    Z = data.shape[1]
    mask = np.repeat(mask_2d[np.newaxis, :, :], Z, axis=0) > 0.5

    # --- RFP threshold ---
    mask_rfp = mask.copy()
    mask_rfp[rfp < rfp_thresh] = False

    # --- Zero-probability threshold ---
    data_masked = data * mask[np.newaxis, :, :, :]
    zero_frac = np.mean(data_masked == 0, axis=0)  # (Z, H, W)
    zero_frac[~mask] = np.nan
    good_voxels = zero_frac < (zero_prob_thresh / 100.0)

    mask_final = mask_rfp & good_voxels

    n_removed = int(np.sum(~good_voxels & mask))
    print(f"  Removed {n_removed} voxels with >{zero_prob_thresh}% zeros")

    # Apply mask
    data = data * mask_final[np.newaxis, :, :, :]

    # Optional width trim
    if keep_width is not None:
        data = data[:, :, :, keep_width[0]:keep_width[1]]
        mask_final = mask_final[:, :, keep_width[0]:keep_width[1]]

    spatial_shape = data.shape[1:]  # (Z, H, W)
    n_valid = int(np.sum(mask_final))
    print(f"  Preprocessed: {data.shape}, mask voxels: {n_valid}")
    return {'data': data, 'mask': mask_final, 'spatial_shape': spatial_shape}


# ============================================================================
# FLATTEN / SELECT / PREPROCESS
# ============================================================================

def flatten_and_mask(
    data_4d: np.ndarray,
    mask_3d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten (T, Z, H, W) → (T, n_valid) keeping only masked voxels.

    Returns
    -------
    data_flat : (T, n_valid)
    mask_flat : (Z*H*W,) bool — positions of valid voxels in the flat volume.
    """
    flat = data_4d.reshape(data_4d.shape[0], -1)
    mask_flat = mask_3d.reshape(-1) > 0
    return flat[:, mask_flat], mask_flat


def select_top_n_voxels(
    data_flat: np.ndarray,
    n: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select the top *n* most variable voxels (by variance along time).

    Parameters
    ----------
    data_flat : (T, V)
    n : int or None
        None keeps all voxels.

    Returns
    -------
    data_selected : (T, n)
    selected_indices : (n,) — indices into *data_flat* columns.
    """
    voxel_vars = np.nanvar(data_flat, axis=0)
    sort_idx = np.argsort(voxel_vars)[::-1]

    if n is not None and n < len(sort_idx):
        sort_idx = sort_idx[:n]
        print(f"  Selected top {n} most variable voxels")
    else:
        print(f"  Using all {len(sort_idx)} voxels")

    return data_flat[:, sort_idx], sort_idx


def apply_preprocessing(
    data: np.ndarray,
    method: str = 'raw',
) -> np.ndarray:
    """Apply optional preprocessing to the (T, V) array.

    Methods
    -------
    'raw'    : no change (already R/R₀ or R/F₂₀).
    'zscore' : per-voxel z-score.
    'center' : per-voxel mean subtraction.
    """
    if method == 'raw':
        print("  Preprocessing: raw")
        return data
    elif method == 'zscore':
        print("  Preprocessing: z-score")
        mean = np.nanmean(data, axis=0, keepdims=True)
        std = np.nanstd(data, axis=0, keepdims=True)
        std[std == 0] = 1.0
        return (data - mean) / std
    elif method == 'center':
        print("  Preprocessing: mean-centered")
        mean = np.nanmean(data, axis=0, keepdims=True)
        return data - mean
    else:
        raise ValueError(f"Unknown method: {method!r}")

# ============================================================================
# SPATIAL COORDINATE MAPPING
# ============================================================================

def preprocessed_idx_to_spatial(
    preprocessed_indices: np.ndarray,
    selected_indices: np.ndarray,
    mask_flat: np.ndarray,
    spatial_shape: Tuple[int, int, int],
) -> np.ndarray:
    """Map column indices of the preprocessed (T, V) array back to (z, h, w).

    Parameters
    ----------
    preprocessed_indices : indices into the preprocessed array's axis-1.
    selected_indices : from ``select_top_n_voxels`` (maps preprocessed → masked).
    mask_flat : from ``flatten_and_mask`` (maps masked → full flat volume).
    spatial_shape : (Z, H, W).

    Returns
    -------
    coords : (N, 3) int array of (z, h, w) coordinates.
    """
    masked_idx = selected_indices[preprocessed_indices]
    flat_positions = np.where(mask_flat)[0][masked_idx]
    coords = np.column_stack(np.unravel_index(flat_positions, spatial_shape))
    return coords

# ============================================================================
# PLOTTING — BASIC VISUALIZATIONS
# ============================================================================

def plot_representative_slices(
    data_4d: np.ndarray,
    mask_3d: np.ndarray,
    frame: int,
    z_indices: Optional[np.ndarray] = None,
    cmap: str = 'viridis',
) -> plt.Figure:
    """Show a few representative z-slices at a single time frame.

    Parameters
    ----------
    data_4d : (T, Z, H, W)
    mask_3d : (Z, H, W) bool
    frame : time index to display.
    z_indices : which z-slices to show (default: first, middle, last).
    """
    n_z = data_4d.shape[1]
    if z_indices is None:
        z_indices = [0, n_z // 2, n_z - 1] if n_z >= 3 else list(range(n_z))

    n = len(z_indices)
    fig, axs = plt.subplots(1, n, figsize=(5 * n, 4), constrained_layout=True)
    if n == 1:
        axs = [axs]

    for i, zi in enumerate(z_indices):
        ax = axs[i]
        sl = data_4d[frame, zi]
        im = ax.imshow(sl, cmap=cmap)
        ax.contour(
            mask_3d[zi].astype(float), colors='white',
            linewidths=0.5, levels=[0.5],
        )
        ax.set_title(f'z{zi}', fontsize=12)
        cbar = fig.colorbar(im, ax=ax, orientation='horizontal',
                            fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=14)
        cbar.set_ticks([np.nanmin(sl), np.nanmax(sl)])
        ax.axis('off')

    return fig


def plot_voxel_heatmap(
    data_2d: np.ndarray,
    fps: float,
    time_window: Optional[Tuple[int, int]] = None,
    max_voxels: int = 50000,
    vmin_pct: float = 0.5,
    vmax_pct: float = 99.0,
    cmap: str = 'viridis',
    figsize: Tuple[float, float] = (6, 6),
) -> plt.Figure:
    """Heatmap of voxel traces, sorted by variance."""
    if time_window is not None:
        sub = data_2d[time_window[0]:time_window[1]]
        t_off = time_window[0]
    else:
        sub = data_2d
        t_off = 0

    var = np.nanvar(sub, axis=0)
    order = np.argsort(var)[::-1]
    n_show = min(max_voxels, sub.shape[1])
    sorted_data = sub[:, order[:n_show]]    

    vmin = np.nanpercentile(sorted_data, vmin_pct)
    vmax = np.nanpercentile(sorted_data, vmax_pct)
    time = (np.arange(sub.shape[0]) + t_off) / fps

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        sorted_data.T, aspect='auto', cmap=cmap,
        extent=[time[0], time[-1], 0, n_show],
        vmin=vmin, vmax=vmax,
    )
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Voxel (sorted by variance)')
    ax.set_title(f'Voxel Activity Heatmap (top {n_show})')
    fig.colorbar(im, ax=ax, label='Activity')
    fig.tight_layout()
    return fig


def plot_voxel_spatial_map(
    voxel_data: np.ndarray,
    voxel_indices: np.ndarray,
    selected_indices: np.ndarray,
    mask_flat: np.ndarray,
    mask_3d: np.ndarray,
    spatial_shape: Tuple[int, int, int],
    cmap: str = 'viridis',
    vmin: float = 0,
    vmax: float = 6,
    nrows: Optional[int] = None,
    ncols: Optional[int] = None,
    figsize: Tuple[float, float] = (12, 10),
    mask_color: str = 'black',
    norm_cmap: Optional[mcolors.Normalize] = None,
    encounter_time: Optional[float] = None,
    num_cbar_ticks: int = 6,
    mask_bg: Optional[str] = None,
) -> plt.Figure:
    """Multi-panel spatial map of voxel values across z-planes.

    Parameters
    ----------
    voxel_data : (N,) — one value per voxel.
    voxel_indices : (N,) — column indices into the preprocessed array.
    selected_indices, mask_flat : from flatten/select pipeline.
    mask_3d : (Z, H, W) bool.
    spatial_shape : (Z, H, W).
    nrows, ncols : grid layout (auto-computed from z-planes if None).
    norm_cmap : optional matplotlib Normalize (e.g. PowerNorm).
    encounter_time : if set, draw arrow on colorbar.
    mask_bg : optional colour string (e.g. ``'black'``).  When set, pixels
        inside the mask that have no data (NaN) are filled with this colour
        instead of the default transparent background.
    """
    coords = preprocessed_idx_to_spatial(
        voxel_indices, selected_indices, mask_flat, spatial_shape,
    )

    if voxel_data.ndim > 1:
        voxel_data = voxel_data.squeeze()
    if len(voxel_data) != len(voxel_indices):
        raise ValueError("voxel_data and voxel_indices length mismatch")

    z_planes = np.unique(coords[:, 0])
    n_planes = len(z_planes)

    if nrows is None or ncols is None:
        ncols = min(n_planes, 5)
        nrows = int(np.ceil(n_planes / ncols))

    # Prepare colour-map copy with transparent bad values so the
    # optional mask_bg layer shows through.
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(alpha=0)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(nrows, ncols, wspace=0.005, hspace=0.005)
    axs = [fig.add_subplot(gs[i // ncols, i % ncols])
           for i in range(nrows * ncols)]

    z, h, w = spatial_shape
    im = None

    for i, z_plane in enumerate(z_planes):
        ax = axs[i]

        # --- optional solid background inside the mask ---
        if mask_bg is not None:
            bg = np.full((h, w, 4), 0.0)  # fully transparent
            bg[mask_3d[z_plane]] = mcolors.to_rgba(mask_bg)
            ax.imshow(bg, interpolation='nearest')

        spatial_map = np.full((h, w), np.nan)
        zmask = coords[:, 0] == z_plane
        zc = coords[zmask]
        spatial_map[zc[:, 1], zc[:, 2]] = voxel_data[zmask]

        if norm_cmap is not None:
            im = ax.imshow(spatial_map, cmap=cmap_obj, norm=norm_cmap)
        else:
            im = ax.imshow(spatial_map, cmap=cmap_obj, vmin=vmin, vmax=vmax)

        ax.contour(
            mask_3d[z_plane].astype(float), colors=mask_color,
            linewidths=0.5, levels=[0.5],
        )
        ax.axis('off')

    for j in range(len(z_planes), len(axs)):
        axs[j].axis('off')

    fig.subplots_adjust(
        left=0.01, right=0.99, top=0.99, bottom=0.06,
        wspace=0.005, hspace=0.005,
    )

    if im is not None:
        cbar_ax = fig.add_axes([0.3, 0.025, 0.4, 0.025])
        cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
        cbar.ax.tick_params(labelsize=12)
        # When using a custom norm, read vmin/vmax from it
        cb_vmin = norm_cmap.vmin if norm_cmap is not None else vmin
        cb_vmax = norm_cmap.vmax if norm_cmap is not None else vmax
        ticks = np.round(np.linspace(cb_vmin, cb_vmax, num_cbar_ticks), 2)
        cbar.set_ticks(ticks)
        if encounter_time is not None:
            cbar.ax.annotate(
                '', xy=(encounter_time, 0), xytext=(encounter_time, 1),
                arrowprops=dict(facecolor='magenta', shrink=0.5),
            )

    return fig







