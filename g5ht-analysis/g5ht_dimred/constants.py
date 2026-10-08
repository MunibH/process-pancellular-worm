"""Constants and the run configuration for g5ht_dimred."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Optional, Tuple

# epochs ------------------------------------------------------------------------------------
EPOCH_CODES = {'pre': 0, 'post': 1, 'transition': -1}
EPOCHS = ('pre', 'post')
EPOCH_COLORS = {'pre': '#4c72b0', 'post': '#dd8452', 'joint': '#333333'}

# methods -----------------------------------------------------------------------------------
METHODS = ('pca', 'ica', 'nmf', 'parcels', 'dmd', 'cpca', 'coding')
METHOD_LABELS = {'pca': 'PCA', 'ica': 'spatial ICA', 'nmf': 'NMF', 'parcels': 'parcellation',
                 'dmd': 'DMD', 'cpca': 'complex PCA', 'coding': 'encounter coding directions',
                 'global': 'global signal'}

# analysis windows (fit rows); 'peri' = encounter + peri_s, 'pre'/'post' = before/after the encounter
WINDOWS = ('all', 'peri', 'pre', 'post')
# steps that are skipped on short single-epoch windows (pre / peri): DMD needs long clean runs
# (fails on pre: 0 pairs), complex PCA and epoch capture are meaningless within one epoch
# (short, low-SNR windows also skip ICA / NMF by default: parcels + PCA + ROI traces only)
LIGHT_WINDOW_SKIP = {'pre': ('dmd', 'cpca', 'epoch_capture', 'ica', 'nmf'), 'peri': ('dmd', 'cpca', 'epoch_capture', 'ica', 'nmf')}

# canonical anatomical ROI order (roi.tif labels), used for cross-dataset profiles -----------
ROI_ORDER = ('procorpus', 'metacorpus', 'isthmus', 'nerve_ring', 'terminal_bulb',
             'dorsal_nerve_cord', 'ventral_nerve_cord')

# QC traces from preprocessed.zarr used to screen components for artifacts ------------------
QC_TRACES = ('global_rfp', 'global_gfp', 'zncc_mean', 'zncc_patch_mean', 'bad_sample_frac', 'missing_frac_t',
             'bleach_rfp', 'null_region', 'head_curv', 'body_curv', 'angvel', 'posture_pc1', 'posture_pc2',
             'posture_pc3', 'posture_pc4')
# posture traces: a separate flag class ('posture-coupled'), shown but never counted as artifact
POSTURE_QC = ('head_curv', 'body_curv', 'angvel', 'posture_pc1', 'posture_pc2', 'posture_pc3', 'posture_pc4')

# suspect-component thresholds -------------------------------------------------------------
# QC traces that indicate ARTIFACTS when a component's (high-passed) time course follows them.
# global_gfp is the population sensor signal itself and bleach_rfp a pure trend: info only.
# null_region is shown (QC_TRACES) but does not flag: after the encounter it carries a tissue-specific
# rise (worm001 scatter test 0.14), so a global 5-HT component would be flagged by it
ARTIFACT_QC = ('global_rfp', 'zncc_mean', 'zncc_patch_mean', 'bad_sample_frac', 'missing_frac_t')

SUSPECT = {
    'qc_abs_r': 0.4,          # |corr| of a high-passed time course with an artifact QC trace
    'edge_ratio': 0.6,        # weighted distance-to-boundary / mean distance (low = edge-dominated)
    'instability_r': 0.4,     # spatial corr of |map| (SNR units) with the RFP-instability map
    'split_half_r': 0.5,      # split-half spatial reproducibility below this
    'bootstrap_r': 0.5,       # bootstrap stability below this
    'posture_abs_r': 0.5,     # |corr| of a high-passed time course with a posture trace -> 'posture-coupled'
}


@dataclass
class DimRedConfig:
    """Everything a standard run needs; saved with every result."""
    run: str = 'default'
    # ---- data
    signal: str = 'dRR0_filtered'           # 'dRR0_filtered' | 'dRR0'
    detrend_s: Optional[float] = None       # remove a running 20th-percentile trend of this window (s) from
                                            #   every voxel (fast, behaviour-locked dynamics; the sustained
                                            #   post-encounter level is dropped). None = keep the step.
    smooth_um: Optional[float] = None       # NaN-aware 3-D Gaussian sigma (um) applied to every frame before
                                            #   pooling; None = chosen by the scale sweep (0 = off)
    scale_sweep: Tuple[float, ...] = (0.0, 1.08, 2.16, 3.24)   # sigmas (um) tried when smooth_um is None
    pool: Tuple[int, int, int] = (1, 1, 1)  # extra (z, y, x) pooling of the preprocessed grid; 'auto' pooling
    auto_pool: bool = True                  #   after smoothing: sigma >= 2 vox -> (1,2,2), >= 3 vox -> (2,2,2)
    scaling: str = 'noise'                  # 'noise' | 'none' | 'zscore'
    scale_floor_pct: float = 5.0            # floor the per-voxel scale at this percentile (no inflated quiet voxels)
    epoch_weighting: str = 'union'          # 'union' (default) | 'none' | 'equal_samples' | 'equal_variance'
    window: str = 'all'                     # 'all' | 'peri' | 'pre' | 'post'   (single-window runs)
    windows: Tuple[str, ...] = WINDOWS      # windows run by pipeline.run (each -> dimred/<run>/<window>/)
    peri_s: Tuple[float, float] = (-60.0, 120.0)     # 'peri' window relative to the encounter (s)
    guard_s: float = 0.0                    # +/- guard around the encounter -> 'transition'
    min_finite: float = 0.9                 # min finite fraction (good frames) per voxel
    max_fill_s: float = 3.0                 # fill NaN gaps up to this long inside fit rows; longer stay NaN
    min_coherence: Optional[float] = None   # extra voxel cut on the preprocess coherence_map (None = preprocess mask only)
    min_snr: Optional[float] = None         # extra voxel cut on the preprocess snr_map (e.g. 1.25); None = mask only
    max_rfp_excess: Optional[float] = None  # drop voxels whose measured RFP noise exceeds this x the model
    max_patch_bad_frac: Optional[float] = None   # drop voxels with more than this fraction of patch-flagged samples
    max_nuisance_frac: Optional[float] = None    # drop voxels whose fast GFP variance is mostly nuisance (regress_* modes)
    max_posture_r: Optional[float] = None   # drop voxels whose high-passed trace correlates more than this with posture PCs
    # ---- encounter coding directions
    baseline_s: Optional[Tuple[float, float]] = None  # baseline rows rel. to the encounter; None = preprocess window
    pre_window_s: Tuple[float, float] = (-30.0, 0.0)  # 'pre' coding window (approach) rel. to the encounter
    post_onset_s: Tuple[float, float] = (0.0, 30.0)   # 'post onset' coding window
    coding_null: int = 200                  # label-shuffle draws for the coding-direction null
    # ---- global signal
    remove_global: bool = True              # also decompose the residual after regressing out the global trace
    # ---- validation splits
    block_s: float = 15.0                   # contiguous time block length for CV / bootstrap
    gap_s: float = 2.0                      # frames dropped at block edges in test sets
    split_block: Tuple[int, int, int] = (2, 6, 6)   # (z, y, x) checkerboard block for voxel halves
    split_guard: int = 1                    # voxels at in-plane block borders belong to neither half
    min_reliable_frac: float = 0.5          # SVCA dim counts only if reliable >= this fraction of its variance
    # ---- rank
    max_rank: int = 40
    min_rank: int = 3
    rank: Optional[int] = None              # fix the rank (None -> chosen by SVCA)
    n_shuffles: int = 20
    min_epoch_s: float = 120.0              # an epoch's SVCA rank is trusted only with this much good data;
                                            #   shorter epochs are capped at min(plateau, PA rank, n_frames/10)
    # ---- methods
    ica_restarts: int = 10
    nmf_ks: Tuple[int, ...] = (3, 4, 6, 8, 12)
    n_nmf: Optional[int] = None             # None -> chosen by split-half reproducibility
    nmf_restarts: int = 3
    parcel_ks: Tuple[int, ...] = (10, 20, 25, 50, 100, 200, 400)
    n_parcels: Optional[int] = None         # None -> chosen from the sweep
    parcel_fallback_k: int = 20             # always also written when no K is reproducible
    dmd_rank: Optional[int] = None          # None -> min(rank, 20)
    dmd_delays: int = 1
    dmd_tls: bool = True
    dmd_horizon_s: float = 5.0              # prediction horizon for choosing the DMD rank
    cpca_band: Tuple[float, float] = (0.01, 0.25)
    cpca_k: int = 6
    # ---- reliability
    n_boot: int = 20
    seed: int = 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in known}
        return cls(**kw)

    def update(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(f'unknown DimRedConfig field {k!r}')
            setattr(self, k, tuple(v) if isinstance(v, list) else v)
        return self

    def dumps(self):
        return json.dumps(self.to_dict(), indent=2)
