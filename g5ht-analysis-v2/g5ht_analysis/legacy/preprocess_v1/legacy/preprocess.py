# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
# ==========================================================================
# g5ht_preprocess.py
# Reusable preprocessing for GRAB-5HT confocal recordings.
# Pipeline: load -> crop -> mask -> spatial-bin -> ratiometric -> dR/R0 -> temporal filter
# Arrays are (T, C, Z, H, W); channel 0 = GFP (signal), channel 1 = RFP (static).
# ==========================================================================
import warnings
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

import numpy as np
import zarr
import tifffile
from scipy.signal import butter, filtfilt
from skimage.measure import block_reduce
from sklearn import mixture
from skimage import morphology
from scipy.ndimage import binary_closing
from skimage.morphology import binary_erosion

import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Configuration (everything you'd change per-dataset lives here)
# --------------------------------------------------------------------------
@dataclass
class PreprocConfig:
    zarr_path: str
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

    # ---- masking -----------------------------------------------------------
    # Method for the RFP intensity floor:
    #   'fixed' -> use rfp_thresh directly
    #   'gmm'   -> fit 2-component GMM (tissue vs background) on RFP reference
    #   'none'  -> no mask applied
    mask_method: str = 'gmm'
    rfp_thresh: float = 60.0               # used when mask_method='fixed'
    gmm_prob_thresh: float = 0.5           # P(tissue) cutoff when mask_method='gmm'
    ref_method: str = 'median'             # temporal collapse for RFP reference

    # morphological cleanup of the 3D mask (in voxels, post-crop pre-bin space)
    min_size_voxels: int = 200             # remove disconnected specks smaller than this
    close_radius: int = 0                  # optional binary closing radius (0 = skip)

    min_rfp_percentile: float = 20.0       # extra expression floor after binning

    # spatial binning (xy=0.36um, z=1.08um -> bin H,W by 3 for ~isotropic ~1.08um voxels)
    bin_z: int = 1
    bin_h: int = 3
    bin_w: int = 3

    # dR/R0 baseline
    baseline_frames: Optional[np.ndarray] = None   # explicit quiescent frames, else percentile
    baseline_percentile: float = 10.0

    # temporal low-pass (set to None to skip). GRAB5HT tau_off ~1.39s -> ~0.72 Hz char. freq
    lowpass_cutoff_hz: Optional[float] = 0.1 # attenuate frequencies above this (Hz). Set to None to skip low-pass filtering.
    lowpass_order: int = 4

    # mask erosion radius (in pixels) to remove edge artifacts from the anatomical mask
    mask_erosion_radius: int = 0 # if 0, no erosion is applied. If >0, the anatomical mask will be eroded by this radius to remove edge artifacts.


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
    return tifffile.imread(mask_path).astype(bool)   # FIX: force boolean (not bitwise ~)


def load_crop(data, cfg, dtype=np.float32):
    """
    Load a (T, C, Z, H, W) crop into RAM as float (FIX: float allows NaN masking).
    """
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
    which P(tissue) == prob_thresh.

    Adapted from voluseg's mask_volumes. For diffuse extracellular signal the
    tissue/background split is exactly the relevant distinction (we are
    thresholding the *static RFP* channel, not detecting cell bodies).

    Parameters
    ----------
    intensities : 1D array
        Positive voxel intensities from the RFP reference volume.
    prob_thresh : float
        P(tissue) cutoff. Higher -> more conservative (smaller) mask.
    n_percentile_samples : int or None
        If set, fit on this many evenly-spaced percentiles instead of raw
        voxels (faster + more stable). If None, uses the original
        5th-95th percentile 0.001-spacing scheme.

    Returns
    -------
    thr_intensity   : float
    thr_probability : float
    diag            : dict with 'voxel_intensity', 'voxel_probability' for plotting
    """
    intensities = intensities[intensities > 0]

    if n_percentile_samples is not None:
        qs = np.linspace(5, 95, n_percentile_samples)
    else:
        qs = np.r_[5:95:0.001]
    voxel_intensity = np.percentile(intensities, qs)[:, None]   # (n, 1)

    gmm = mixture.GaussianMixture(
        n_components=2, max_iter=100, n_init=10
    ).fit(voxel_intensity)

    voxel_probability = gmm.predict_proba(voxel_intensity)      # (n, 2)

    # Identify the high-intensity (tissue) component:
    #   for each component find its peak location in intensity space,
    #   then pick whichever peaks at higher intensity
    component_peak_idx = np.argmax(voxel_probability, axis=0)   # (2,)
    tissue_component = np.argmax(voxel_intensity[component_peak_idx].flatten())
    voxel_probability = voxel_probability[:, tissue_component]  # (n,)

    # threshold at P(tissue) == prob_thresh
    ix = np.argmin(np.abs(voxel_probability - prob_thresh))
    thr_intensity = float(voxel_intensity[ix, 0])
    thr_probability = float(voxel_probability[ix])

    diag = {
        'voxel_intensity': voxel_intensity[:, 0],
        'voxel_probability': voxel_probability,
    }
    return thr_intensity, thr_probability, diag


def build_valid_mask(mask2d, rfp_ref, cfg, return_diag=False):
    """
    Combine the anatomical mask with an RFP intensity floor, then clean up.

    mask2d  : (H, W) full-frame boolean anatomical mask
    rfp_ref : (Z, H', W') CROPPED reference RFP volume (e.g. temporal median)
    Returns boolean (Z, H', W'); True = keep.

    Steps
    -----
    1. Crop the anatomical mask to match rfp_ref and broadcast over Z.
    2. RFP intensity floor:
         'fixed' -> rfp_ref >= cfg.rfp_thresh
         'gmm'   -> GMM tissue/background split at cfg.gmm_prob_thresh
    3. Combine anat & bright.
    4. Morphological cleanup: optional closing, remove small components.
    """
    mask_crop = mask2d[_rng(cfg.h_range), _rng(cfg.w_range)]        # (H', W')
    anat = np.broadcast_to(mask_crop[None, :, :], rfp_ref.shape)   # over cropped Z

    # ---- RFP intensity floor ----
    diag = None
    if cfg.mask_method == 'gmm':
        # Fit GMM only within the anatomical mask so background outside
        # the worm doesn't skew the tissue/background split.
        inside_vals = rfp_ref[anat]
        inside_vals = inside_vals[np.isfinite(inside_vals)]
        thr_intensity, thr_prob, diag = gmm_intensity_threshold(
            inside_vals, prob_thresh=cfg.gmm_prob_thresh
        )
        diag['thr_intensity'] = thr_intensity
        diag['thr_probability'] = thr_prob
        bright = rfp_ref >= thr_intensity
    elif cfg.mask_method == 'fixed':
        bright = rfp_ref >= cfg.rfp_thresh
    else:
        raise ValueError(f"mask_method must be 'gmm' or 'fixed', got {cfg.mask_method!r}")

    valid = anat & bright
    valid = cleanup_mask(valid, cfg)

    return (valid, diag) if return_diag else valid


def cleanup_mask(valid, cfg):
    """Morphological cleanup shared by all masking methods: optional closing then despeckle."""
    if cfg.close_radius > 0:
        valid = binary_closing(valid, iterations=cfg.close_radius)
    if cfg.min_size_voxels > 0:
        valid = morphology.remove_small_objects(valid, cfg.min_size_voxels)
    return valid


def apply_valid_mask(vol_tzhw, valid):
    """Set invalid voxels (broadcast over time) to NaN. Returns a copy."""
    out = vol_tzhw.copy()
    out[:, ~valid] = np.nan
    return out


# --------------------------------------------------------------------------
# Mask diagnostics
# --------------------------------------------------------------------------
def plot_mask_diagnostics(rfp_ref, valid, diag=None, n_slices=6):
    """
    Visualize the mask: GMM histograms (if gmm) + per-Z overlays.

    rfp_ref : (Z, H', W') reference RFP volume
    valid   : (Z, H', W') boolean mask
    diag    : dict from build_valid_mask(..., return_diag=True), or None
    """
    # ---- GMM histograms ----
    if diag is not None:
        vi = diag['voxel_intensity']
        vp = diag['voxel_probability']
        thr_i = diag['thr_intensity']
        thr_p = diag['thr_probability']

        fig, ax = plt.subplots(1, 3, figsize=(18, 4))
        ax[0].hist(vi, bins=100, color='steelblue', alpha=0.8)
        ax[0].axvline(thr_i, color='r', lw=2, label=f'thr={thr_i:.1f}')
        ax[0].set_xlabel('RFP intensity'); ax[0].set_title('Intensity + threshold')
        ax[0].legend()

        ax[1].plot(vi, vp, lw=2, color='steelblue')
        ax[1].plot(thr_i, thr_p, 'rx', ms=12, mew=3)
        ax[1].set_xlabel('RFP intensity'); ax[1].set_ylabel('P(tissue)')
        ax[1].set_title('Intensity-probability curve')

        ax[2].hist(vp, bins=100, color='steelblue', alpha=0.8)
        ax[2].axvline(thr_p, color='r', lw=2, label=f'thr={thr_p:.2f}')
        ax[2].set_xlabel('P(tissue)'); ax[2].set_title('Probability + threshold')
        ax[2].legend()
        plt.tight_layout(); plt.show()

    # ---- per-Z overlays ----
    Z = rfp_ref.shape[0]
    z_slices = np.linspace(0, Z - 1, min(n_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])

    fig, axes = plt.subplots(len(z_slices), 3, figsize=(11, 3 * len(z_slices)))
    if len(z_slices) == 1:
        axes = axes[None, :]

    for i, z in enumerate(z_slices):
        axes[i, 0].imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
        axes[i, 0].set_title(f'RFP  Z={z}'); axes[i, 0].axis('off')

        axes[i, 1].imshow(valid[z], cmap='gray')
        axes[i, 1].set_title(f'Mask  Z={z}'); axes[i, 1].axis('off')

        overlay = np.zeros((*rfp_ref[z].shape, 3))
        overlay[:, :, 0] = np.clip((rfp_ref[z] - vmin) / (vmax - vmin + 1e-8), 0, 1)
        overlay[:, :, 1] = valid[z].astype(float) * 0.6
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f'Overlay  Z={z}'); axes[i, 2].axis('off')

    plt.tight_layout(); plt.show()


# --------------------------------------------------------------------------
# Spatial binning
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
    with warnings.catch_warnings():                    # silence "Mean of empty slice"
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return block_reduce(vol_tzhw, block_size=(1, bin_z, bin_h, bin_w), func=func)


# --------------------------------------------------------------------------
# Ratiometric correction & normalization
# --------------------------------------------------------------------------
def compute_ratio(gfp, rfp, cfg, eps=1e-6):
    """
    GFP/RFP ratio (corrects motion/bleaching). An expression floor removes
    voxels whose static RFP is too dim to trust (set to NaN).
    """
    rfp_mean = np.nanmean(rfp, axis=0, keepdims=True)            # (1, Z, H, W)
    floor = np.nanpercentile(rfp_mean, cfg.min_rfp_percentile)
    expressed = rfp_mean > floor
    return np.where(expressed, gfp / (rfp + eps), np.nan)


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


def temporal_lowpass(vol_tzhw, cfg):
    """
    Zero-phase Butterworth low-pass along TIME (axis 0). FIX: NaN-safe — only
    voxels finite across ALL frames are filtered; the rest stay NaN.
    """
    if cfg.lowpass_cutoff_hz is None:
        return vol_tzhw
    T = vol_tzhw.shape[0]
    flat = vol_tzhw.reshape(T, -1)
    out = np.full_like(flat, np.nan)
    valid_cols = np.all(np.isfinite(flat), axis=0)
    b, a = butter(cfg.lowpass_order, cfg.lowpass_cutoff_hz / (cfg.fps / 2), btype='low')
    out[:, valid_cols] = filtfilt(b, a, flat[:, valid_cols], axis=0)
    return out.reshape(vol_tzhw.shape)


# --------------------------------------------------------------------------
# Top-level pipeline
# --------------------------------------------------------------------------
@dataclass
class ProcessedRecording:
    ratio: np.ndarray             # (T, Z, H, W)  raw GFP/RFP ratio
    dRR0: np.ndarray              # (T, Z, H, W)  normalized
    dRR0_filtered: np.ndarray     # (T, Z, H, W)  low-pass filtered
    valid_mask: np.ndarray        # (Z, H, W)     binned valid mask
    cfg: PreprocConfig


def preprocess_dataset(data, mask2d, cfg, 
                       verbose=True,
                       plot_mask=False, only_mask=False,
                       return_rfp=False):
    '''
    Args:
        data : zarr array (T, C, Z, H, W)
        mask2d : 2D anatomical mask (H, W)
        cfg : PreprocConfig
        verbose : bool, print progress
        plot_mask : bool, show mask diagnostics
        only_mask : bool, skip all processing and return only the valid mask
        return_rfp : bool, if true, also return rfp reference volume used to obtain proc.valid_mask
    Returns:
        ProcessedRecording
        [if return_rfp] rfp_ref volume (Z,H,W)
    '''

    log = print if verbose else (lambda *a, **k: None)

    if only_mask & return_rfp:
        return_rfp = False # can't return rfp if only_mask is True

    # 1. load crop into RAM as float
    arr = load_crop(data, cfg)                          # (T, C, Z, H, W)
    gfp = arr[:, cfg.gfp_chan]                          # (T, Z, H, W)
    rfp = arr[:, cfg.rfp_chan]
    log(f'Loaded crop {arr.shape}  ->  gfp/rfp {gfp.shape}')

    # 2. valid mask from anatomy + RFP floor (GMM or fixed)
    if cfg.mask_method == 'none':
        cfg.rfp_thresh = 0.0
    rfp_ref = reference_volume(rfp, method=cfg.ref_method)
    mask2d = binary_erosion(mask2d, np.ones((2*cfg.mask_erosion_radius+1,1),dtype=bool)) if cfg.mask_erosion_radius > 0 else mask2d
    valid, mask_diag = build_valid_mask(mask2d, rfp_ref, cfg, return_diag=True)
    log(f'Mask method: {cfg.mask_method}  ->  '
        f'valid voxels: {int(valid.sum())} / {valid.size} '
        f'({100*valid.mean():.1f}%)')
    if cfg.mask_method == 'gmm':
        log(f'  GMM threshold: intensity={mask_diag["thr_intensity"]:.1f}, '
            f'P(tissue)={mask_diag["thr_probability"]:.2f}')

    if plot_mask:
        plot_mask_diagnostics(rfp_ref, valid, mask_diag)

    if only_mask:
        return ProcessedRecording(
            ratio=None, dRR0=None, dRR0_filtered=None,
            valid_mask=valid, cfg=cfg
        )

    # 3. NaN-out invalid voxels
    gfp = apply_valid_mask(gfp, valid)
    rfp = apply_valid_mask(rfp, valid)

    # 4. spatial binning (data + mask)
    gfp_b = spatial_bin(gfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    rfp_b = spatial_bin(rfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    valid_b = spatial_bin(valid[None].astype(float),
                          cfg.bin_z, cfg.bin_h, cfg.bin_w)[0] > 0.5
    log(f'Binned {gfp.shape}  ->  {gfp_b.shape}')

    # 5-7. ratio -> dR/R0 -> temporal low-pass
    ratio  = compute_ratio(gfp_b, rfp_b, cfg)
    dRR0   = compute_dRR0(ratio, cfg)
    dRR0_f = temporal_lowpass(dRR0, cfg)
    
    if return_rfp:
        return ProcessedRecording(ratio, dRR0, dRR0_f, valid_b, cfg), rfp_b
    else:
        return ProcessedRecording(ratio, dRR0, dRR0_f, valid_b, cfg)


def save_processed(proc, out_path):
    """Persist results + config to a new zarr for downstream analyses."""
    root = zarr.open(out_path, mode='w')
    root['ratio']         = proc.ratio
    root['dRR0']          = proc.dRR0
    root['dRR0_filtered'] = proc.dRR0_filtered
    root['valid_mask']    = proc.valid_mask
    for k, v in asdict(proc.cfg).items():
        if v is not None and not isinstance(v, np.ndarray):
            root.attrs[k] = v
    print(f'Saved -> {out_path}')


# --------------------------------------------------------------------------
# QC helpers
# --------------------------------------------------------------------------
def masked_mip(vol_zhw, valid_zhw):
    """Max-projection over Z, over H, and over W (separately with invalid voxels masked (transparent in imshow)."""
    mipz = np.nanmax(np.where(valid_zhw, vol_zhw, np.nan), axis=0) # masked max-Z projection
    miph = np.nanmax(np.where(valid_zhw, vol_zhw, np.nan), axis=1) # masked max-H projection
    mipw = np.nanmax(np.where(valid_zhw, vol_zhw, np.nan), axis=2) # masked max-W projection
    
    return np.ma.masked_invalid(mipz), np.ma.masked_invalid(miph), np.ma.masked_invalid(mipw)


def population_trace(vol_tzhw):
    """MIP over Z then mean over H,W -> a single (T,) population trace."""
    return np.nanmean(np.nanmax(vol_tzhw, axis=1), axis=(1, 2))