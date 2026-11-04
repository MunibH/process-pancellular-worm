# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/preprocess_methods.py
# Verbatim legacy code; reads registered zarr (v1 preprocessing methods). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
# ==========================================================================
# preprocess_methods.py
# Consolidated preprocessing pipeline for GRAB-5HT confocal recordings.
# Single source of truth for: loading, masking (GMM/fixed/otsu/adaptive, with
# threshold sweeps + island removal), spatial smoothing (bin/gaussian),
# ratiometric normalization (dR/R0 / robust z-score / rolling baseline),
# temporal filtering (causal/acausal Butterworth low-pass), SNR diagnostics,
# method-comparison/validation helpers, and standard plotting functions.
#
# Pipeline: load -> crop -> mask -> spatial-smooth -> ratiometric -> dR/R0 ->
#           temporal filter
# Arrays are (T, C, Z, H, W); channel 0 = GFP (signal), channel 1 = RFP (static).
# ==========================================================================
import warnings
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import zarr
import tifffile
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, lfilter
from scipy import ndimage
from skimage.measure import block_reduce
from skimage import morphology
from skimage.filters import threshold_otsu, threshold_local
from skimage.morphology import binary_erosion
from sklearn import mixture


# --------------------------------------------------------------------------
# Configuration (everything you'd change per-dataset lives here)
# --------------------------------------------------------------------------
@dataclass
class PreprocConfig:
    zarr_path: Optional[str] = None # should usually provide
    mask_path: Optional[str] = None       # if None, read from zarr attrs['fixed_mask_path']

    # acquisition
    fps: float = 1 / 0.533                 # volumes / second

    # crop (None -> full extent), given as (start, stop)
    t_range: Optional[Tuple[int, int]] = None
    z_range: Optional[Tuple[int, int]] = None
    h_range: Optional[Tuple[int, int]] = None
    w_range: Optional[Tuple[int, int]] = None

    # channels
    gfp_chan: int = 0
    rfp_chan: int = 1

    # ---- masking ------------------------------------------------------
    # 'fixed' -> rfp_thresh; 'gmm' -> 2-component GMM (default, best validated);
    # 'otsu' -> global Otsu; 'adaptive' -> per-slice local threshold; 'none' -> off
    mask_method: str = 'gmm' # 'fixed', 'gmm', 'otsu', 'adaptive', 'none', 'adaptive_fixed'
    rfp_thresh: float = 50.0               # used when mask_method='fixed'
    gmm_prob_thresh: float = 0.5           # P(tissue) cutoff when mask_method='gmm'
    adaptive_block_size: int = 51          # used when mask_method='adaptive'
    adaptive_offset: float = 0.0
    ref_method: str = 'median'             # temporal collapse for RFP reference

    # morphological cleanup of the 3D mask (in voxels, post-crop pre-smooth space)
    min_size_voxels: int = 200             # remove disconnected specks smaller than this
    close_radius: int = 0                  # optional binary closing radius (0 = skip)
    keep_largest_component: bool = True    # drop all but the largest 3D connected blob
    component_connectivity: int = 1        # 1/2/3 = 6/18/26-connected neighborhood
    mask_erosion_radius: int = 0           # erode the 2D anatomical mask before use

    min_rfp_percentile: float = 10.0       # extra expression floor after spatial smoothing

    # ---- spatial smoothing ---------------------------------------------
    # 'gaussian' (default, edge-preserving, keeps native resolution) or 'bin'
    # (block-average, reduces resolution) or 'none' or 'bin_gaussian'
    spatial_method: str = 'bin_gaussian'
    smooth_sigma: Tuple[float, float, float] = (0, 1.5, 1.5)   # (Z,H,W) gaussian sigma
    bin_z: int = 1
    bin_h: int = 3
    bin_w: int = 3

    # ---- normalization ---------------------------------------------------
    # 'dRR0' (default, global-percentile baseline), 'robust_zscore', or 'rolling'
    norm_method: str = 'dRR0'
    baseline_frames: Optional[np.ndarray] = None   # explicit quiescent frames, else percentile
    baseline_percentile: float = 10.0
    rolling_window_frames: int = 61
    rolling_percentile: float = 10.0

    # ---- temporal filter --------------------------------------------------
    # Butterworth low-pass. GRAB5HT tau_off ~1.39s -> ~0.72 Hz characteristic freq.
    lowpass_cutoff_hz: Optional[float] = 0.3   # None -> skip temporal filtering
    lowpass_order: int = 4
    lowpass_causal: bool = True   # True: lfilter (causal, no future leakage, has phase lag)
                                   # False: filtfilt (zero-phase, acausal, uses future samples)


def _rng(r):
    """Convert an optional (start, stop) tuple into a slice."""
    return slice(*r) if r is not None else slice(None)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def open_zarr(path, mode='r'):
    return zarr.open(path, mode=mode)


def load_mask(mask_path):
    """Load the 2D anatomical mask as boolean (H, W)."""
    return tifffile.imread(mask_path).astype(bool)


def load_crop(data, cfg, dtype=np.float32):
    """Load a (T, C, Z, H, W) crop into RAM as float (float allows NaN masking)."""
    sl = (_rng(cfg.t_range), slice(None), _rng(cfg.z_range),
          _rng(cfg.h_range), _rng(cfg.w_range))
    return np.asarray(data[sl]).astype(dtype)


# --------------------------------------------------------------------------
# Masking
# --------------------------------------------------------------------------
def reference_volume(vol_tzhw, method='median'):
    """Collapse a (T, Z, H, W) stack over time -> (Z, H, W)."""
    return (np.nanmedian if method == 'median' else np.nanmean)(vol_tzhw, axis=0)


def gmm_intensity_threshold(intensities, prob_thresh=0.5, n_percentile_samples=None):
    """
    Fit a 2-component Gaussian Mixture Model to voxel intensities to separate
    tissue (high) from background (low), and return the intensity threshold at
    which P(tissue) == prob_thresh. Adapted from voluseg's mask_volumes.

    Returns thr_intensity, thr_probability, diag (dict for plotting).
    """
    intensities = intensities[intensities > 0]

    if n_percentile_samples is not None:
        qs = np.linspace(5, 95, n_percentile_samples)
    else:
        qs = np.r_[5:95:0.001]
    voxel_intensity = np.percentile(intensities, qs)[:, None]   # (n, 1)

    gmm = mixture.GaussianMixture(n_components=2, max_iter=100, n_init=10).fit(voxel_intensity)
    voxel_probability = gmm.predict_proba(voxel_intensity)      # (n, 2)

    component_peak_idx = np.argmax(voxel_probability, axis=0)
    tissue_component = np.argmax(voxel_intensity[component_peak_idx].flatten())
    voxel_probability = voxel_probability[:, tissue_component]

    ix = np.argmin(np.abs(voxel_probability - prob_thresh))
    thr_intensity = float(voxel_intensity[ix, 0])
    thr_probability = float(voxel_probability[ix])

    diag = {'voxel_intensity': voxel_intensity[:, 0], 'voxel_probability': voxel_probability}
    return thr_intensity, thr_probability, diag


def cleanup_mask(valid, cfg):
    """Morphological cleanup shared by all masking methods: closing, despeckle,
    and (default on) keep only the largest 3D connected component -- removes
    small disconnected islands that a size-only cutoff can leave behind."""
    if cfg.close_radius > 0:
        valid = ndimage.binary_closing(valid, iterations=cfg.close_radius)
    if cfg.min_size_voxels > 0:
        valid = morphology.remove_small_objects(valid, min_size=cfg.min_size_voxels)
    if cfg.keep_largest_component:
        valid = keep_largest_components(valid, n=1, connectivity=cfg.component_connectivity)
    return valid


def keep_largest_components(valid, n=1, connectivity=1):
    """
    Replace `valid` with only its n largest connected components (3D), to
    remove small disconnected specks that a size-only cutoff
    (cfg.min_size_voxels / remove_small_objects) can leave behind when they
    happen to be just above the size threshold -- e.g. isolated GMM-mask
    islands separated from the main worm body by a thin dim region.

    valid        : (Z, H, W) boolean mask.
    n            : number of largest components to keep.
    connectivity : 1 (6-connected/faces), 2 (18-connected/edges), or
                   3 (26-connected/corners) 3D neighborhood.
    """
    struct = ndimage.generate_binary_structure(3, connectivity)
    labels, n_labels = ndimage.label(valid, structure=struct)
    if n_labels <= n:
        return valid.copy()

    sizes = ndimage.sum(valid, labels, index=np.arange(1, n_labels + 1))
    keep_labels = np.argsort(sizes)[::-1][:n] + 1
    return np.isin(labels, keep_labels)


def otsu_mask(mask2d, rfp_ref, cfg, return_diag=False):
    """Global Otsu threshold on the RFP reference, fit inside the anatomical mask."""
    mask_crop = mask2d[_rng(cfg.h_range), _rng(cfg.w_range)]
    anat = np.broadcast_to(mask_crop[None, :, :], rfp_ref.shape)

    inside_vals = rfp_ref[anat]
    inside_vals = inside_vals[np.isfinite(inside_vals)]
    thr = float(threshold_otsu(inside_vals))

    valid = cleanup_mask(anat & (rfp_ref >= thr), cfg)
    if not return_diag:
        return valid
    return valid, {'thr_intensity': thr, 'voxel_intensity': inside_vals}


def adaptive_local_mask(mask2d, rfp_ref, cfg, return_diag=False, fixed_thresh=False):
    """Per-Z-slice local adaptive threshold (skimage.filters.threshold_local),
    for scenes with spatially varying background/illumination."""
    block_size = cfg.adaptive_block_size + (1 - cfg.adaptive_block_size % 2)  # force odd
    mask_crop = mask2d[_rng(cfg.h_range), _rng(cfg.w_range)]
    anat = np.broadcast_to(mask_crop[None, :, :], rfp_ref.shape)

    thr_maps = np.empty_like(rfp_ref)
    for z in range(rfp_ref.shape[0]):
        slc = rfp_ref[z]
        finite = np.where(np.isfinite(slc), slc, np.nanmin(slc))
        thr_maps[z] = threshold_local(finite, block_size=block_size, offset=cfg.adaptive_offset)

    if fixed_thresh:
        valid = cleanup_mask(anat & (rfp_ref >= thr_maps) & (rfp_ref >= cfg.rfp_thresh), cfg)
    else:
        valid = cleanup_mask(anat & (rfp_ref >= thr_maps), cfg)
    if not return_diag:
        return valid
    return valid, {'thr_map': thr_maps}


def build_valid_mask(mask2d, rfp_ref, cfg, return_diag=False):
    """
    Combine the anatomical mask with an RFP intensity floor, then clean up.

    mask2d  : (H, W) full-frame boolean anatomical mask
    rfp_ref : (Z, H', W') CROPPED reference RFP volume (e.g. temporal median)
    Returns boolean (Z, H', W'); True = keep.
    """
    
    mask_crop = mask2d[_rng(cfg.h_range), _rng(cfg.w_range)]
    anat = np.broadcast_to(mask_crop[None, :, :], rfp_ref.shape)
    diag = None

    
    if cfg.mask_method == 'otsu':
        return otsu_mask(mask2d, rfp_ref, cfg, return_diag=return_diag)
    
    if cfg.mask_method == 'adaptive':
        return adaptive_local_mask(mask2d, rfp_ref, cfg, return_diag=return_diag)
    elif cfg.mask_method == 'adaptive_fixed':
        return adaptive_local_mask(mask2d, rfp_ref, cfg, return_diag=return_diag, fixed_thresh=True)
    
    if cfg.mask_method == 'gmm':
        inside_vals = rfp_ref[anat]
        inside_vals = inside_vals[np.isfinite(inside_vals)]
        thr_intensity, thr_prob, diag = gmm_intensity_threshold(inside_vals, prob_thresh=cfg.gmm_prob_thresh)
        diag['thr_intensity'] = thr_intensity
        diag['thr_probability'] = thr_prob
        bright = rfp_ref >= thr_intensity
    elif cfg.mask_method == 'fixed':
        bright = rfp_ref >= cfg.rfp_thresh
    elif cfg.mask_method == 'none':
        bright = np.ones_like(rfp_ref, dtype=bool)
    else:
        raise ValueError(f"mask_method must be 'fixed'/'gmm'/'otsu'/'adaptive'/'none', got {cfg.mask_method!r}")

    valid = cleanup_mask(anat & bright, cfg)
    return (valid, diag) if return_diag else valid


def _find_knee(x, y):
    """Classic elbow/knee finder: point of max perpendicular distance from the
    line connecting the first and last (normalized) points of a curve."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xn = (x - x.min()) / (x.max() - x.min() + 1e-12)
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    p1, p2 = np.array([xn[0], yn[0]]), np.array([xn[-1], yn[-1]])
    line_vec = p2 - p1
    line_unit = line_vec / (np.linalg.norm(line_vec) + 1e-12)
    pts = np.stack([xn, yn], axis=1) - p1
    proj = np.outer(pts @ line_unit, line_unit)
    dist = np.linalg.norm(pts - proj, axis=1)
    return float(x[np.argmax(dist)])


def sweep_gmm_threshold(mask2d, rfp_ref, cfg, sweep=None, auto_select=True):
    """
    Sweep cfg.gmm_prob_thresh and report mask size (%) at each value. If
    auto_select, also return the "knee" threshold -- the point where raising
    the threshold further starts eating into real signal rather than just
    trimming background (see _find_knee).

    Returns (DataFrame, best_threshold_or_None).
    """
    if sweep is None:
        sweep = np.linspace(0.05, 0.95, 19)
    sizes = np.array([
        build_valid_mask(mask2d, rfp_ref, PreprocConfig(**{**cfg.__dict__, 'gmm_prob_thresh': v, 'mask_method': 'gmm'})).mean()
        for v in sweep
    ])
    df = pd.DataFrame({'gmm_prob_thresh': sweep, 'pct_valid': sizes, 'slope': np.gradient(sizes, sweep)})
    best = _find_knee(sweep, sizes) if auto_select else None
    return df, best


def apply_valid_mask(vol_tzhw, valid):
    """Set invalid voxels (broadcast over time) to NaN. Returns a copy."""
    out = vol_tzhw.copy()
    out[:, ~valid] = np.nan
    return out


# --------------------------------------------------------------------------
# Spatial smoothing
# --------------------------------------------------------------------------
def spatial_bin(vol_tzhw, bin_z=1, bin_h=3, bin_w=3, func=np.nanmean):
    """
    Bin a (T, Z, H, W) stack by aggregating blocks. NaN-aware (nanmean default).
    Edges are cropped so dims are divisible (avoids block_reduce zero-padding).
    """
    T, Z, H, W = vol_tzhw.shape
    Zc, Hc, Wc = (Z // bin_z) * bin_z, (H // bin_h) * bin_h, (W // bin_w) * bin_w
    if (Zc, Hc, Wc) != (Z, H, W):
        vol_tzhw = vol_tzhw[:, :Zc, :Hc, :Wc]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return block_reduce(vol_tzhw, block_size=(1, bin_z, bin_h, bin_w), func=func)
    
def spatial_bin_zhw(vol_zhw, bin_z=1, bin_h=3, bin_w=3, func=np.nanmean):
    """
    Bin a (Z, H, W) stack by aggregating blocks. NaN-aware (nanmean default).
    Edges are cropped so dims are divisible (avoids block_reduce zero-padding).
    """
    Z, H, W = vol_zhw.shape
    Zc, Hc, Wc = (Z // bin_z) * bin_z, (H // bin_h) * bin_h, (W // bin_w) * bin_w
    if (Zc, Hc, Wc) != (Z, H, W):
        vol_zhw = vol_zhw[:Zc, :Hc, :Wc]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return block_reduce(vol_zhw, block_size=(bin_z, bin_h, bin_w), func=func)


def gaussian_smooth_spatial(vol_tzhw, valid_mask, sigma=(0, 1.5, 1.5)):
    """
    NaN/mask-aware Gaussian spatial smoothing (normalized convolution): an
    edge-preserving alternative to block-binning that doesn't blur signal
    into/out of the tissue mask boundary and doesn't discard resolution.

    vol_tzhw   : (T, Z, H, W) array, may contain NaN outside valid_mask (and,
                 e.g. via compute_ratio's expression floor, at extra voxels
                 inside valid_mask -- those are treated as holes too, not
                 filled in, so the smoothing can never shrink the NaN set).
    valid_mask : (Z, H, W) boolean, True = keep.
    sigma      : Gaussian sigma per (Z, H, W) axis (same for every frame).
    Returns (T, Z, H, W) smoothed array; NaN wherever the input was NaN.
    """
    out = np.empty_like(vol_tzhw, dtype=np.float32)
    for t in range(vol_tzhw.shape[0]):
        finite = valid_mask & np.isfinite(vol_tzhw[t])   # true (per-frame) hole set
        weight = finite.astype(np.float32)
        data0 = np.where(finite, vol_tzhw[t], 0.0)

        w_conv = ndimage.gaussian_filter(weight, sigma=sigma)
        d_conv = ndimage.gaussian_filter(data0, sigma=sigma)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[t] = d_conv / w_conv
        out[t, ~finite] = np.nan
    return out


def upsample_mask_to(mask, target_shape):
    """Nearest-neighbor upsample a coarser (e.g. binned) mask to target_shape
    (each target dim must be an integer multiple of the mask's matching dim)."""
    factors = tuple(int(round(t / m)) for t, m in zip(target_shape, mask.shape))
    up = np.kron(mask.astype(np.uint8), np.ones(factors, dtype=np.uint8))
    return up[:target_shape[0], :target_shape[1], :target_shape[2]].astype(bool)


def align_for_overlay(img_zhw, mask_zhw):
    """
    Make an (often full-resolution) image and a (possibly binned/coarser) mask
    share the same (Z,H,W) shape for overlay plotting, without distorting
    either -- upsamples the mask (nearest-neighbor) and crops the image to the
    mask's covered extent (binning crops remainder edges, so they may differ
    by a few pixels).
    """
    if img_zhw.shape == mask_zhw.shape:
        return img_zhw, mask_zhw
    mask_up = upsample_mask_to(mask_zhw, img_zhw.shape)
    return img_zhw, mask_up


# --------------------------------------------------------------------------
# Ratiometric correction & normalization
# --------------------------------------------------------------------------
def compute_ratio(gfp, rfp, cfg, eps=1e-6):
    """
    GFP/RFP ratio (corrects motion/bleaching). An expression floor removes
    voxels whose static RFP is too dim to trust (set to NaN).
    """
    rfp_mean = np.nanmean(rfp, axis=0, keepdims=True)
    floor = np.nanpercentile(rfp_mean, cfg.min_rfp_percentile)
    expressed = rfp_mean > floor
    return np.where(expressed, gfp / (rfp + eps), np.nan)


def _baseline_indices(ratio, cfg):
    """Boolean (T,) baseline selector: explicit baseline_frames if given, else
    the low-percentile tail of the population trace."""
    if cfg.baseline_frames is not None:
        idx = np.zeros(ratio.shape[0], dtype=bool)
        idx[cfg.baseline_frames] = True
        return idx
    pop = np.nanmean(ratio, axis=(1, 2, 3))
    thr = np.nanpercentile(pop, cfg.baseline_percentile)
    return pop <= thr


def compute_dRR0(ratio, cfg):
    """
    (R - R0)/R0. R0 = mean over baseline frames if given, else a low percentile
    across time (robust to transients). NaN-aware.
    """
    if cfg.baseline_frames is not None:
        R0 = np.nanmean(ratio[cfg.baseline_frames], axis=0, keepdims=True)
    else:
        R0 = np.nanpercentile(ratio, cfg.baseline_percentile, axis=0, keepdims=True)
    return (ratio - R0) / (R0 + 1e-6)


def compute_robust_zscore(ratio, cfg):
    """
    Per-voxel robust z-score: (ratio - median) / (1.4826 * MAD), computed over
    the same baseline definition as compute_dRR0. Less sensitive to the
    outlier transients that a mean/percentile baseline can be pulled by.
    """
    base = ratio[_baseline_indices(ratio, cfg)]
    med = np.nanmedian(base, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(base - med), axis=0, keepdims=True)
    return (ratio - med) / (1.4826 * mad + 1e-6)


def compute_rolling_baseline_dRR0(ratio, cfg, min_periods=None):
    """
    dR/R0 with a per-voxel sliding-window percentile baseline instead of one
    global R0 -- tracks slow drift (e.g. residual bleaching) that a single
    global baseline can't. NaN-aware; only voxels finite across all frames are
    processed, others stay NaN.

    Uses cfg.rolling_window_frames / cfg.rolling_percentile.
    """
    T = ratio.shape[0]
    flat = ratio.reshape(T, -1)
    out = np.full_like(flat, np.nan)
    valid_cols = np.all(np.isfinite(flat), axis=0)

    window = cfg.rolling_window_frames
    if min_periods is None:
        min_periods = max(1, window // 4)

    df = pd.DataFrame(flat[:, valid_cols])
    R0 = df.rolling(window, center=True, min_periods=min_periods).quantile(cfg.rolling_percentile / 100.0)
    R0 = R0.bfill().ffill().to_numpy()

    out[:, valid_cols] = (flat[:, valid_cols] - R0) / (R0 + 1e-6)
    return out.reshape(ratio.shape)


def normalize(ratio, cfg):
    """Dispatch to the configured normalization method (cfg.norm_method)."""
    if cfg.norm_method == 'dRR0':
        return compute_dRR0(ratio, cfg)
    if cfg.norm_method == 'robust_zscore':
        return compute_robust_zscore(ratio, cfg)
    if cfg.norm_method == 'rolling':
        return compute_rolling_baseline_dRR0(ratio, cfg)
    raise ValueError(f"norm_method must be 'dRR0'/'robust_zscore'/'rolling', got {cfg.norm_method!r}")


# --------------------------------------------------------------------------
# Temporal filtering
# --------------------------------------------------------------------------
def temporal_lowpass(vol_tzhw, cfg):
    """
    Butterworth low-pass along TIME (axis 0). NaN-safe -- only voxels finite
    across ALL frames are filtered; the rest stay NaN.

    cfg.lowpass_causal=True  -> lfilter: causal, no future-sample leakage,
                                 introduces phase lag (use before correlating
                                 with behavior, to avoid look-ahead bias).
    cfg.lowpass_causal=False -> filtfilt: zero-phase, acausal (uses future
                                 samples), better waveform fidelity for
                                 pure signal-quality inspection.
    """
    if cfg.lowpass_cutoff_hz is None:
        return vol_tzhw
    T = vol_tzhw.shape[0]
    flat = vol_tzhw.reshape(T, -1)
    out = np.full_like(flat, np.nan)
    valid_cols = np.all(np.isfinite(flat), axis=0)
    b, a = butter(cfg.lowpass_order, cfg.lowpass_cutoff_hz / (cfg.fps / 2), btype='low')
    if cfg.lowpass_causal:
        out[:, valid_cols] = lfilter(b, a, flat[:, valid_cols], axis=0)
    else:
        out[:, valid_cols] = filtfilt(b, a, flat[:, valid_cols], axis=0)
    return out.reshape(vol_tzhw.shape)

# --------------------------------------------------------------------------
# Temporal filtering
# --------------------------------------------------------------------------
def temporal_lowpass_2d(vol_tf, fps, cutoff_hz, order, causal=True):
    """
    Butterworth low-pass along TIME (axis 0). NaN-safe -- only voxels finite
    across ALL frames are filtered; the rest stay NaN.

    excepts a numpy array of shape (t, N), where N are features/voxels/etc

    cfg.lowpass_causal=True  -> lfilter: causal, no future-sample leakage,
                                 introduces phase lag (use before correlating
                                 with behavior, to avoid look-ahead bias).
    cfg.lowpass_causal=False -> filtfilt: zero-phase, acausal (uses future
                                 samples), better waveform fidelity for
                                 pure signal-quality inspection.
    """

    T = vol_tf.shape[0]
    flat = vol_tf
    out = np.full_like(flat, np.nan)
    valid_cols = np.all(np.isfinite(flat), axis=0)
    b, a = butter(order, cutoff_hz / (fps / 2), btype='low')
    if causal:
        out[:, valid_cols] = lfilter(b, a, flat[:, valid_cols], axis=0)
    else:
        out[:, valid_cols] = filtfilt(b, a, flat[:, valid_cols], axis=0)
    return out


# --------------------------------------------------------------------------
# SNR diagnostics
# --------------------------------------------------------------------------
def compute_snr_map(dRR0, dRR0_filtered, valid_mask):
    """
    Per-voxel, baseline-free SNR: variance of the low-passed (smoothed) signal
    over variance of the high-frequency residual (dRR0 - dRR0_filtered).
    Usable anywhere valid_mask is True, without needing defined
    baseline/response epochs.
    """
    residual = dRR0 - dRR0_filtered
    signal_var = np.nanvar(dRR0_filtered, axis=0)
    noise_var = np.nanvar(residual, axis=0)
    snr = signal_var / (noise_var + 1e-12)
    snr = np.where(valid_mask, snr, np.nan)
    return snr


def snr_baseline_vs_response(trace, baseline_idx, response_idx):
    """
    Ratio of response variance to baseline variance for a 1D trace (e.g. a
    population trace, or one voxel's time series). >1 means the "response"
    epoch has more spread than the quiescent baseline epoch.
    """
    base_var = np.nanvar(trace[baseline_idx])
    resp_var = np.nanvar(trace[response_idx])
    return float(resp_var / (base_var + 1e-12))


def mean_snr(snr_map, valid_mask):
    """Scalar summary of compute_snr_map's output, restricted to valid_mask."""
    return float(np.nanmean(np.where(valid_mask, snr_map, np.nan)))


# --------------------------------------------------------------------------
# QC helpers
# --------------------------------------------------------------------------
def masked_mip(vol_zhw, valid_zhw):
    """Max-projection over Z, over H, and over W separately, invalid voxels
    masked (transparent in imshow)."""
    mipz = np.nanmax(np.where(valid_zhw, vol_zhw, np.nan), axis=0)
    miph = np.nanmax(np.where(valid_zhw, vol_zhw, np.nan), axis=1)
    mipw = np.nanmax(np.where(valid_zhw, vol_zhw, np.nan), axis=2)
    return np.ma.masked_invalid(mipz), np.ma.masked_invalid(miph), np.ma.masked_invalid(mipw)


def population_trace(vol_tzhw):
    """MIP over Z then mean over H,W -> a single (T,) population trace."""
    return np.nanmean(np.nanmax(vol_tzhw, axis=1), axis=(1, 2))


def check_saturation(arr, dtype_max=None, frac_thresh=1e-4):
    """
    Flag pixel saturation/clipping in a raw (T,C,Z,H,W) or (T,Z,H,W) array:
    a nontrivial fraction of voxels sitting at the sensor's max value usually
    means clipped intensities, which will corrupt the ratio/dR-R0 downstream.

    dtype_max : max representable value (default: dtype's max for ints, or
                the array's own max for floats already cast down).
    Returns (frac_saturated, is_saturated_bool).
    """
    if dtype_max is None:
        dtype_max = np.iinfo(arr.dtype).max if np.issubdtype(arr.dtype, np.integer) else float(np.nanmax(arr))
    frac = float(np.mean(arr >= dtype_max))
    return frac, frac > frac_thresh


def qc_report(proc, snr_thresh=2.0, min_pct_valid=0.05, max_pct_valid=0.95):
    """
    Print a quick PASS/WARN report on a ProcessedRecording: mask size sanity,
    mean SNR, and residual NaN fraction in the final dRR0_filtered.
    """
    pct_valid = float(proc.valid_mask.mean())
    msgs = []
    msgs.append(('PASS' if min_pct_valid <= pct_valid <= max_pct_valid else 'WARN',
                 f'valid_mask covers {pct_valid:.1%} of the crop'))

    if proc.snr_map is not None:
        m_snr = mean_snr(proc.snr_map, proc.valid_mask)
        msgs.append(('PASS' if m_snr >= snr_thresh else 'WARN', f'mean SNR = {m_snr:.2f} (thresh {snr_thresh})'))

    if proc.dRR0_filtered is not None:
        finite_frac = float(np.isfinite(proc.dRR0_filtered[:, proc.valid_mask]).mean())
        msgs.append(('PASS' if finite_frac > 0.99 else 'WARN', f'{finite_frac:.1%} finite dRR0 within mask'))

    for status, msg in msgs:
        print(f'[{status}] {msg}')
    return msgs


# --------------------------------------------------------------------------
# Top-level pipeline
# --------------------------------------------------------------------------
@dataclass
class ProcessedRecording:
    gfp: np.ndarray               # (T, Z, H, W)  raw GFP signal
    rfp: np.ndarray               # (T, Z, H, W)  raw RFP signal
    ratio: np.ndarray             # (T, Z, H, W)  raw GFP/RFP ratio
    dRR0: np.ndarray              # (T, Z, H, W)  normalized
    dRR0_filtered: np.ndarray     # (T, Z, H, W)  temporally filtered
    valid_mask: np.ndarray        # (Z, H, W)     valid mask (bin/gaussian resolution)
    cfg: PreprocConfig
    rfp_ref: Optional[np.ndarray] = None   # (Z, H, W) native-resolution RFP reference
    snr_map: Optional[np.ndarray] = None   # (Z, H, W) per-voxel SNR


def preprocess_dataset(data, mask2d, cfg, verbose=True, plot_mask=False, only_mask=False, only_binned=False):
    """
    Full pipeline: load -> crop -> mask -> spatial-smooth -> ratio -> dR/R0 ->
    temporal filter -> SNR map.

    Defaults (see PreprocConfig): GMM masking, largest-connected-component
    cleanup, Gaussian spatial smoothing (sigma~1.5), causal Butterworth
    low-pass. Use sweep_gmm_threshold() beforehand to pick cfg.gmm_prob_thresh.
    """
    log = print if verbose else (lambda *a, **k: None)

    arr = load_crop(data, cfg)
    gfp = arr[:, cfg.gfp_chan]
    rfp = arr[:, cfg.rfp_chan]
    log(f'Loaded crop {arr.shape}  ->  gfp/rfp {gfp.shape}')

    mask2d_eff = (binary_erosion(mask2d, np.ones((2 * cfg.mask_erosion_radius + 1, 1), dtype=bool))
                  if cfg.mask_erosion_radius > 0 else mask2d)
    rfp_ref = reference_volume(rfp, method=cfg.ref_method)

    valid, mask_diag = build_valid_mask(mask2d_eff, rfp_ref, cfg, return_diag=True)
    log(f'Mask method: {cfg.mask_method}  ->  valid voxels: {int(valid.sum())} / {valid.size} ({100*valid.mean():.1f}%)')
    if cfg.mask_method == 'gmm' and mask_diag is not None:
        log(f'  GMM threshold: intensity={mask_diag["thr_intensity"]:.1f}, P(tissue)={mask_diag["thr_probability"]:.2f}')

    if plot_mask:
        plot_mask_diagnostics(rfp_ref, valid, mask_diag)

    if only_mask:
        return ProcessedRecording(ratio=None, dRR0=None, dRR0_filtered=None,
                                   valid_mask=valid, cfg=cfg, rfp_ref=rfp_ref)

    gfp = apply_valid_mask(gfp, valid)
    rfp = apply_valid_mask(rfp, valid)

    if cfg.spatial_method == 'bin':
        gfp_s = spatial_bin(gfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        rfp_s = spatial_bin(rfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        valid_s = spatial_bin(valid[None].astype(float), cfg.bin_z, cfg.bin_h, cfg.bin_w)[0] > 0.5
        rfp_ref = spatial_bin_zhw(rfp_ref, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    elif cfg.spatial_method == 'gaussian':
        gfp_s = gaussian_smooth_spatial(gfp, valid, cfg.smooth_sigma)
        rfp_s = gaussian_smooth_spatial(rfp, valid, cfg.smooth_sigma)
        valid_s = valid
    elif cfg.spatial_method == 'bin_gaussian':
        gfp_s = spatial_bin(gfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        rfp_s = spatial_bin(rfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        valid_s = spatial_bin(valid[None].astype(float), cfg.bin_z, cfg.bin_h, cfg.bin_w)[0] > 0.5
        gfp_s = gaussian_smooth_spatial(gfp_s, valid_s, cfg.smooth_sigma)
        rfp_s = gaussian_smooth_spatial(rfp_s, valid_s, cfg.smooth_sigma)
        rfp_ref = spatial_bin_zhw(rfp_ref, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    elif cfg.spatial_method == 'none':
        gfp_s, rfp_s, valid_s = gfp, rfp, valid
    else:
        raise ValueError(f"spatial_method must be 'gaussian'/'bin'/'none', got {cfg.spatial_method!r}")
    log(f'Spatial smoothing ({cfg.spatial_method}): {gfp.shape}  ->  {gfp_s.shape}')

    if only_binned:
        return ProcessedRecording(gfp=gfp_s, rfp=rfp_s, ratio=None, dRR0=None, dRR0_filtered=None,
                                   valid_mask=valid, cfg=cfg, rfp_ref=rfp_ref)

    ratio = compute_ratio(gfp_s, rfp_s, cfg)
    dRR0 = normalize(ratio, cfg)
    dRR0_f = temporal_lowpass(dRR0, cfg)
    snr_map = compute_snr_map(dRR0, dRR0_f, valid_s)
    log(f'Mean SNR (signal/residual variance): {mean_snr(snr_map, valid_s):.2f}')

    return ProcessedRecording(gfp=gfp_s, rfp=rfp_s, ratio=ratio, dRR0=dRR0, dRR0_filtered=dRR0_f, valid_mask=valid_s, cfg=cfg, rfp_ref=rfp_ref, snr_map=snr_map)

def preprocess_gfp(gfp, cfg):
    '''
        a debugging function mostly.
        expects gfp to be the same as gfp_s from preprocess_dataset(), which you get by calling preprocess_dataset() and extracting the gfp_s component.
        returns the preprocessed GFP signal (same shape as input).
    '''
    norm = normalize(gfp, cfg)
    filt = temporal_lowpass(norm, cfg)

    return filt

def save_processed(proc, out_path):
    """Persist results + config to a new zarr for downstream analyses."""
    root = zarr.open(out_path, mode='w')
    root['ratio'] = proc.ratio
    root['dRR0'] = proc.dRR0
    root['dRR0_filtered'] = proc.dRR0_filtered
    root['valid_mask'] = proc.valid_mask
    if proc.rfp_ref is not None:
        root['rfp_ref'] = proc.rfp_ref
    if proc.snr_map is not None:
        root['snr_map'] = proc.snr_map
    for k, v in asdict(proc.cfg).items():
        if v is not None and not isinstance(v, np.ndarray):
            root.attrs[k] = v
    print(f'Saved -> {out_path}')


def load_processed(path):
    """Reload a ProcessedRecording previously written by save_processed()."""
    root = zarr.open(path, mode='r')
    cfg_fields = {f: root.attrs[f] for f in PreprocConfig.__dataclass_fields__ if f in root.attrs}
    cfg = PreprocConfig(**cfg_fields)
    return ProcessedRecording(
        ratio=np.asarray(root['ratio']), dRR0=np.asarray(root['dRR0']),
        dRR0_filtered=np.asarray(root['dRR0_filtered']), valid_mask=np.asarray(root['valid_mask']) > 0,
        cfg=cfg,
        rfp_ref=np.asarray(root['rfp_ref']) if 'rfp_ref' in root else None,
        snr_map=np.asarray(root['snr_map']) if 'snr_map' in root else None,
    )


# --------------------------------------------------------------------------
# Method comparison / validation
# --------------------------------------------------------------------------
def _dice(a, b):
    inter = np.logical_and(a, b).sum()
    return 2 * inter / (a.sum() + b.sum() + 1e-12)


def spatial_smoothness(vol_zhw, valid_zhw):
    """
    Two smoothness numbers for a single (Z,H,W) frame restricted to valid_zhw:
      - grad_mag  : mean |gradient| magnitude (H,W) within the mask (lower = smoother)
      - autocorr1 : mean lag-1 spatial autocorrelation, H and W directions
                     averaged (higher = smoother)
    """
    vol = np.where(valid_zhw, vol_zhw, np.nan)
    gy, gx = np.gradient(vol, axis=(1, 2))
    grad_mag = np.nanmean(np.sqrt(gy**2 + gx**2))

    def lag1_corr(a, axis):
        a0 = np.take(a, range(a.shape[axis] - 1), axis=axis)
        a1 = np.take(a, range(1, a.shape[axis]), axis=axis)
        m = np.isfinite(a0) & np.isfinite(a1)
        if m.sum() < 2:
            return np.nan
        return float(np.corrcoef(a0[m], a1[m])[0, 1])

    autocorr1 = np.nanmean([lag1_corr(vol, 1), lag1_corr(vol, 2)])
    return float(grad_mag), float(autocorr1)


def mask_stability_over_time(data, mask2d, cfg, mask_fn, n_windows=3):
    """
    Recompute the valid mask (via mask_fn(mask2d, rfp_ref, cfg)) separately
    over n_windows disjoint time chunks; report pairwise Dice overlap. Low
    pairwise Dice means the mask is sensitive to which frames define the RFP
    reference (e.g. motion, photobleaching drift).
    """
    T = data.shape[0]
    edges = np.linspace(0, T, n_windows + 1).astype(int)
    masks = []
    for i in range(n_windows):
        sub_cfg = PreprocConfig(**{**cfg.__dict__, 't_range': (edges[i], edges[i + 1])})
        arr = load_crop(data, sub_cfg)
        rfp_ref = reference_volume(arr[:, cfg.rfp_chan], method=cfg.ref_method)
        masks.append(np.asarray(mask_fn(mask2d, rfp_ref, cfg)))

    dice_scores = [_dice(masks[i], masks[j]) for i in range(n_windows) for j in range(i + 1, n_windows)]
    return float(np.mean(dice_scores)), masks


_PARAM_TO_MASK_METHOD = {'rfp_thresh': 'fixed', 'gmm_prob_thresh': 'gmm'}


def mask_threshold_sensitivity(mask2d, rfp_ref, cfg, param_name, sweep):
    """
    Sweep one threshold-like knob (e.g. 'rfp_thresh' or 'gmm_prob_thresh') and
    report mask size (%) at each value, plus the local slope around the
    configured operating point (flatter = more robust choice of threshold).
    Forces cfg.mask_method to the method that actually uses param_name.
    """
    forced_method = _PARAM_TO_MASK_METHOD.get(param_name, cfg.mask_method)
    sizes = np.array([
        build_valid_mask(mask2d, rfp_ref, PreprocConfig(**{**cfg.__dict__, param_name: v, 'mask_method': forced_method})).mean()
        for v in sweep
    ])
    return pd.DataFrame({param_name: sweep, 'pct_valid': sizes, 'slope': np.gradient(sizes, sweep)})


def compare_masking_methods(data, mask2d, cfg, methods=('fixed', 'gmm', 'otsu', 'adaptive'), z_slices=3):
    """Run each masking method, return (summary DataFrame, comparison figure)."""
    arr = load_crop(data, cfg)
    rfp_ref = reference_volume(arr[:, cfg.rfp_chan], method=cfg.ref_method)

    results = {}
    for m in methods:
        sub_cfg = PreprocConfig(**{**cfg.__dict__, 'mask_method': m})
        valid = build_valid_mask(mask2d, rfp_ref, sub_cfg)
        fn = (lambda m2d, ref, c, _m=m: build_valid_mask(m2d, ref, PreprocConfig(**{**c.__dict__, 'mask_method': _m})))
        stability, _ = mask_stability_over_time(data, mask2d, cfg, fn, n_windows=3)
        results[m] = {'valid': valid, 'pct_valid': float(valid.mean()), 'stability_dice': stability}

    ref_mask = results[methods[0]]['valid']
    df = pd.DataFrame({
        'method': methods,
        'pct_valid': [results[m]['pct_valid'] for m in methods],
        'stability_dice': [results[m]['stability_dice'] for m in methods],
        f'dice_vs_{methods[0]}': [_dice(results[m]['valid'], ref_mask) for m in methods],
    })

    Z = rfp_ref.shape[0]
    z_idx = np.linspace(0, Z - 1, min(z_slices, Z), dtype=int)
    fig, axes = plt.subplots(len(z_idx), len(methods), figsize=(3 * len(methods), 3 * len(z_idx)))
    axes = np.atleast_2d(axes)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])
    for j, m in enumerate(methods):
        for i, z in enumerate(z_idx):
            ax = axes[i, j]
            ax.imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
            ax.contour(results[m]['valid'][z], colors='lime', linewidths=1)
            if i == 0:
                ax.set_title(m)
            ax.set_xlabel('W (px)'); ax.set_ylabel(f'Z={z}\nH (px)' if j == 0 else '')
    plt.tight_layout()
    return df, fig


def compare_normalization_methods(gfp_s, rfp_s, cfg, methods=('dRR0', 'robust_zscore', 'rolling'), response_idx=None):
    """Run each normalization method on already-smoothed gfp/rfp, return (df, figure)."""
    ratio = compute_ratio(gfp_s, rfp_s, cfg)
    base_idx = _baseline_indices(ratio, cfg)
    response_idx = ~base_idx if response_idx is None else response_idx

    traces, snrs = {}, {}
    for m in methods:
        sub_cfg = PreprocConfig(**{**cfg.__dict__, 'norm_method': m})
        out = normalize(ratio, sub_cfg)
        trace = population_trace(out)
        traces[m] = trace
        snrs[m] = snr_baseline_vs_response(trace, base_idx, response_idx)

    df = pd.DataFrame({'method': methods, 'snr_response_vs_baseline': [snrs[m] for m in methods]})

    fig, ax = plt.subplots(figsize=(10, 3))
    for m in methods:
        ax.plot(traces[m], label=m)
    ax.set_xlabel('frame'); ax.set_ylabel('population trace'); ax.legend()
    plt.tight_layout()
    return df, fig


def compare_smoothing_methods(gfp, rfp, valid, cfg, frame_idx=None, sigmas=(1.0, 1.5, 2.0), z_slice=None):
    """Compare block-binning vs Gaussian smoothing (at a few sigmas) on the
    dR/R0 output, both starting from the same masked (unsmoothed) gfp/rfp.
    Returns (df, figure)."""
    binned_cfg = PreprocConfig(**{**cfg.__dict__, 'spatial_method': 'bin'})
    gfp_b = spatial_bin(gfp, binned_cfg.bin_z, binned_cfg.bin_h, binned_cfg.bin_w)
    rfp_b = spatial_bin(rfp, binned_cfg.bin_z, binned_cfg.bin_h, binned_cfg.bin_w)
    valid_b = spatial_bin(valid[None].astype(float), binned_cfg.bin_z, binned_cfg.bin_h, binned_cfg.bin_w)[0] > 0.5
    dRR0_binned = compute_dRR0(compute_ratio(gfp_b, rfp_b, binned_cfg), binned_cfg)

    z_slice_b = dRR0_binned.shape[1] // 2 if z_slice is None else z_slice
    frame_idx = dRR0_binned.shape[0] // 2 if frame_idx is None else frame_idx

    rows, frames = [], {}
    frames['binned'] = dRR0_binned[frame_idx, z_slice_b]
    grad, ac = spatial_smoothness(dRR0_binned[frame_idx], valid_b)
    rows.append({'method': 'binned', 'sigma': 0.0, 'grad_mag': grad, 'autocorr1': ac})

    ratio_native = compute_ratio(gfp, rfp, cfg)
    dRR0_native = compute_dRR0(ratio_native, cfg)
    z_slice_n = dRR0_native.shape[1] // 2 if z_slice is None else z_slice
    for s in sigmas:
        smoothed = gaussian_smooth_spatial(dRR0_native, valid, sigma=(0, s, s))
        frames[f'gaussian_s{s}'] = smoothed[frame_idx, z_slice_n]
        grad, ac = spatial_smoothness(smoothed[frame_idx], valid)
        rows.append({'method': 'gaussian', 'sigma': s, 'grad_mag': grad, 'autocorr1': ac})

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 3))
    vmin, vmax = np.nanpercentile(list(frames.values())[0], [2, 98])
    for ax, (name, im) in zip(np.atleast_1d(axes), frames.items()):
        ax.imshow(im, vmin=vmin, vmax=vmax, cmap='coolwarm')
        ax.set_title(name, fontsize=9); ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')
    plt.tight_layout()
    return df, fig


def run_validation_suite(data, mask2d, cfg, out_dir=None):
    """Run all three comparisons with sensible defaults; return dict of (df, fig) pairs.
    Optionally saves figures to out_dir."""
    import os

    results = {'masking': compare_masking_methods(data, mask2d, cfg)}

    arr = load_crop(data, cfg)
    rfp_ref = reference_volume(arr[:, cfg.rfp_chan], method=cfg.ref_method)
    valid = build_valid_mask(mask2d, rfp_ref, cfg)
    gfp = apply_valid_mask(arr[:, cfg.gfp_chan], valid)
    rfp = apply_valid_mask(arr[:, cfg.rfp_chan], valid)

    results['normalization'] = compare_normalization_methods(gfp, rfp, cfg)
    results['smoothing'] = compare_smoothing_methods(gfp, rfp, valid, cfg)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        for name, (df, fig) in results.items():
            fig.savefig(os.path.join(out_dir, f'{name}_comparison.png'), dpi=150)
            df.to_csv(os.path.join(out_dir, f'{name}_comparison.csv'), index=False)

    return results


# --------------------------------------------------------------------------
# Standard plotting functions
# --------------------------------------------------------------------------
def plot_mask_diagnostics(rfp_ref, valid, diag=None, n_slices=6):
    """Visualize the mask: GMM/Otsu histograms (if available) + per-Z overlays,
    all with pixel-index axes."""
    if diag is not None and 'voxel_intensity' in diag and 'voxel_probability' in diag:
        vi, vp = diag['voxel_intensity'], diag['voxel_probability']
        thr_i, thr_p = diag['thr_intensity'], diag['thr_probability']

        fig, ax = plt.subplots(1, 3, figsize=(18, 4))
        ax[0].hist(vi, bins=100, color='steelblue', alpha=0.8)
        ax[0].axvline(thr_i, color='r', lw=2, label=f'thr={thr_i:.1f}')
        ax[0].set_xlabel('RFP intensity'); ax[0].set_title('Intensity + threshold'); ax[0].legend()

        ax[1].plot(vi, vp, lw=2, color='steelblue')
        ax[1].plot(thr_i, thr_p, 'rx', ms=12, mew=3)
        ax[1].set_xlabel('RFP intensity'); ax[1].set_ylabel('P(tissue)'); ax[1].set_title('Intensity-probability curve')

        ax[2].hist(vp, bins=100, color='steelblue', alpha=0.8)
        ax[2].axvline(thr_p, color='r', lw=2, label=f'thr={thr_p:.2f}')
        ax[2].set_xlabel('P(tissue)'); ax[2].set_title('Probability + threshold'); ax[2].legend()
        plt.tight_layout(); plt.show()

    Z = rfp_ref.shape[0]
    z_slices = np.linspace(0, Z - 1, min(n_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])

    fig, axes = plt.subplots(len(z_slices), 3, figsize=(11, 3 * len(z_slices)))
    if len(z_slices) == 1:
        axes = axes[None, :]

    for i, z in enumerate(z_slices):
        axes[i, 0].imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
        axes[i, 0].set_title(f'RFP  Z={z}')
        axes[i, 1].imshow(valid[z], cmap='gray')
        axes[i, 1].set_title(f'Mask  Z={z}')

        overlay = np.zeros((*rfp_ref[z].shape, 3))
        overlay[:, :, 0] = np.clip((rfp_ref[z] - vmin) / (vmax - vmin + 1e-8), 0, 1)
        overlay[:, :, 1] = valid[z].astype(float) * 0.6
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f'Overlay  Z={z}')
        for ax in axes[i]:
            ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')

    plt.tight_layout(); plt.show()


def plot_gmm_threshold_sweep(mask2d, rfp_ref, cfg, prob_sweep=None, z_slices=3, n_show=5):
    """
    Sweep cfg.gmm_prob_thresh, show (1) pct-valid vs threshold curve with the
    configured operating point + auto-detected knee marked, and (2) mask
    contour overlays at a few representative thresholds.
    """
    if prob_sweep is None:
        prob_sweep = np.linspace(0.05, 0.95, 19)
    sens_df, knee = sweep_gmm_threshold(mask2d, rfp_ref, cfg, sweep=prob_sweep, auto_select=True)

    show_vals = np.linspace(prob_sweep.min(), prob_sweep.max(), n_show)
    Z = rfp_ref.shape[0]
    z_idx = np.linspace(0, Z - 1, min(z_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])

    fig = plt.figure(figsize=(2.5 * n_show, 2.5 * (1 + len(z_idx))))
    gs = fig.add_gridspec(1 + len(z_idx), n_show, height_ratios=[1.2] + [1] * len(z_idx))

    ax_curve = fig.add_subplot(gs[0, :])
    ax_curve.plot(sens_df['gmm_prob_thresh'], sens_df['pct_valid'], '-o')
    ax_curve.axvline(cfg.gmm_prob_thresh, color='r', ls='--', label=f'current={cfg.gmm_prob_thresh}')
    if knee is not None:
        ax_curve.axvline(knee, color='g', ls=':', label=f'auto knee={knee:.2f}')
    ax_curve.set_xlabel('gmm_prob_thresh'); ax_curve.set_ylabel('pct valid'); ax_curve.legend()

    for j, val in enumerate(show_vals):
        sub_cfg = PreprocConfig(**{**cfg.__dict__, 'gmm_prob_thresh': val, 'mask_method': 'gmm'})
        valid = build_valid_mask(mask2d, rfp_ref, sub_cfg)
        for i, z in enumerate(z_idx):
            ax = fig.add_subplot(gs[i + 1, j])
            ax.imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
            ax.contour(valid[z], colors='lime', linewidths=1)
            ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)' if j == 0 else '')
            if i == 0:
                ax.set_title(f'{val:.2f}', fontsize=9)

    plt.tight_layout()
    return sens_df, knee, fig


def plot_spatial_mip(vol_zhw, valid_zhw, frame_idx=None, cmap='coolwarm', vlim_pct=(2, 98)):
    """MIP over Z, H, and W of a single frame (or an already-2D+ volume),
    with pixel-index axes and colorbars."""
    mipz, miph, mipw = masked_mip(vol_zhw, valid_zhw)
    vmin, vmax = np.nanpercentile(vol_zhw, vlim_pct)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    title_suffix = '' if frame_idx is None else f' @ t={frame_idx}'
    for ax, (name, im) in zip(axes, [('MIP-Z', mipz), ('MIP-H', miph), ('MIP-W', mipw)]):
        h = ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f'{name}{title_suffix}', fontsize=9)
        ax.set_xlabel('W (px)' if name != 'MIP-W' else 'H (px)')
        ax.set_ylabel('H (px)' if name == 'MIP-Z' else 'Z (slice)')
        fig.colorbar(h, ax=ax, fraction=0.046)
    plt.tight_layout()
    return fig


def plot_population_trace(dRR0, fps=None, ax=None, label=None):
    """Population dR/R0 trace over time (Z-MIP then spatial mean)."""
    trace = population_trace(dRR0)
    t = np.arange(len(trace)) / fps if fps else np.arange(len(trace))
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(t, trace, lw=1, label=label)
    ax.set_xlabel('time (s)' if fps else 'frame'); ax.set_ylabel('population dR/R0')
    if label:
        ax.legend()
    return ax


def plot_kymograph(dRR0, valid_mask, axis='W', fps=None, ax=None, cmap='plasma'):
    """
    Space-time heatmap of activity: Z-MIP the volume, then collapse the other
    spatial axis (mean), leaving position (along `axis`) vs time. Reveals
    spatiotemporal structure (traveling activity, drift) at a glance.
    """
    zmip = np.nanmax(np.where(valid_mask[None], dRR0, np.nan), axis=1)   # (T, H, W)
    kymo = np.nanmean(zmip, axis=1) if axis == 'W' else np.nanmean(zmip, axis=2)  # (T, position)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3))
    T = kymo.shape[0]
    extent = [0, T / fps if fps else T, kymo.shape[1], 0]
    im = ax.imshow(kymo.T, aspect='auto', cmap=cmap, extent=extent,
                    vmin=np.nanpercentile(kymo, 2), vmax=np.nanpercentile(kymo, 98))
    ax.set_xlabel('time (s)' if fps else 'frame'); ax.set_ylabel(f'{axis} position (px)')
    plt.colorbar(im, ax=ax, label='dR/R0', fraction=0.02)
    return ax


def plot_snr_map(snr_map, z_slices=4):
    """Per-Z SNR maps (from compute_snr_map), pixel-index axes."""
    Z = snr_map.shape[0]
    z_idx = np.linspace(0, Z - 1, min(z_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(snr_map, [2, 98])

    fig, axes = plt.subplots(1, len(z_idx), figsize=(3 * len(z_idx), 3))
    for ax, z in zip(np.atleast_1d(axes), z_idx):
        h = ax.imshow(snr_map[z], vmin=vmin, vmax=vmax, cmap='viridis')
        ax.set_title(f'SNR Z={z}', fontsize=9); ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')
        fig.colorbar(h, ax=ax, fraction=0.046)
    plt.tight_layout()
    return fig


def plot_full_qc(proc, behavior_traces=None, n_z=4, frame_idx=None):
    """
    One-stop QC figure combining spatial and temporal views of a
    ProcessedRecording, to sanity-check a chosen preprocessing combo before
    PCA/NMF:
      - Row 1: RFP reference + mask contour, a few Z slices (anatomical QC;
               mask is upsampled/aligned to the RFP reference's native
               resolution via align_for_overlay so the two always line up)
      - Row 2: dRR0_filtered MIPs (Z, H, W projections) at one frame
      - Row 3: population trace over time
      - Row 4: SNR map (a Z slice) -- per-voxel signal-vs-residual-noise ratio
      - Row 5: space-time kymograph (mean over H, Z-MIP'd)
      - optional extra rows: aligned behavior traces (dict name->array)

    proc            : preprocess_methods.ProcessedRecording (needs .rfp_ref
                      and .snr_map, both set by preprocess_dataset())
    behavior_traces : optional dict {name: (T,) array} plotted below the pop trace
    """
    dRR0 = proc.dRR0_filtered
    valid = proc.valid_mask
    T = dRR0.shape[0]
    frame_idx = T // 2 if frame_idx is None else frame_idx

    n_extra = len(behavior_traces) if behavior_traces else 0
    fig = plt.figure(figsize=(14, 3 + 3 + 2.5 + 2.5 + 2.5 + 2 * n_extra))
    gs = fig.add_gridspec(5 + n_extra, max(n_z, 3), height_ratios=[1, 1, 0.8, 1, 1.2] + [0.8] * n_extra)

    # Row 1: anatomical QC (native-resolution RFP + upsampled/aligned mask)
    if proc.rfp_ref is not None:
        rfp_ref, valid_up = align_for_overlay(proc.rfp_ref, valid)
        Z = rfp_ref.shape[0]
        z_idx = np.linspace(0, Z - 1, min(n_z, Z), dtype=int)
        vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])
        for i, z in enumerate(z_idx):
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
            ax.contour(valid_up[z], colors='lime', linewidths=1)
            ax.set_title(f'RFP+mask Z={z}', fontsize=8); ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')

    # Row 2: dRR0 spatial MIPs at one frame
    mipz, miph, mipw = masked_mip(dRR0[frame_idx], valid)
    vmin2, vmax2 = np.nanpercentile(dRR0[frame_idx], [2.5, 97.5])
    for i, (name, im) in enumerate(zip(['MIP-Z', 'MIP-H', 'MIP-W'], [mipz, miph, mipw])):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im, cmap='plasma', vmin=vmin2, vmax=vmax2)
        ax.set_title(f'{name} @ t={frame_idx}', fontsize=8); 
        if name=='MIP-Z':
            ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')
        elif name=='MIP-H':
            ax.set_xlabel('W (px)'); ax.set_ylabel('Z (px)')
        elif name=='MIP-W':
            ax.set_xlabel('H (px)'); ax.set_ylabel('Z (px)')

    # Row 3: population trace
    ax_pop = fig.add_subplot(gs[2, :])
    plot_population_trace(dRR0, fps=proc.cfg.fps, ax=ax_pop)
    ax_pop.axvline(frame_idx / proc.cfg.fps, color='r', ls='--', lw=1)

    # Row 4: SNR map (mid Z slice)
    if proc.snr_map is not None:
        z_mid = proc.snr_map.shape[0] // 2
        ax_snr = fig.add_subplot(gs[3, 0])
        h = ax_snr.imshow(proc.snr_map[z_mid], cmap='viridis',
                           vmin=np.nanpercentile(proc.snr_map, 2), vmax=np.nanpercentile(proc.snr_map, 98))
        ax_snr.set_title(f'SNR Z={z_mid}', fontsize=8); ax_snr.set_xlabel('W (px)'); ax_snr.set_ylabel('H (px)')
        fig.colorbar(h, ax=ax_snr, fraction=0.046)

    # Row 5: space-time kymograph
    ax_kymo = fig.add_subplot(gs[4, :])
    plot_kymograph(dRR0, valid, fps=proc.cfg.fps, ax=ax_kymo)

    # optional behavior rows, aligned by frame index
    if behavior_traces:
        for k, (name, trace) in enumerate(behavior_traces.items()):
            ax = fig.add_subplot(gs[5 + k, :], sharex=ax_pop)
            t = np.arange(len(trace)) / proc.cfg.fps
            ax.plot(t, trace, lw=1, color='darkorange')
            ax.set_ylabel(name); ax.set_xlabel('time (s)')

    plt.tight_layout()
    return fig
