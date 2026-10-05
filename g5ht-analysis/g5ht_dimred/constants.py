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
METHODS = ('pca', 'ica', 'parcels', 'dmd', 'cpca')
METHOD_LABELS = {'pca': 'PCA', 'ica': 'spatial ICA', 'parcels': 'parcellation',
                 'dmd': 'DMD', 'cpca': 'complex PCA'}

# canonical anatomical ROI order (roi.tif labels), used for cross-dataset profiles -----------
ROI_ORDER = ('procorpus', 'metacorpus', 'isthmus', 'nerve_ring', 'terminal_bulb',
             'dorsal_nerve_cord', 'ventral_nerve_cord')

# QC traces from preprocessed.zarr used to screen components for artifacts ------------------
QC_TRACES = ('global_rfp', 'global_gfp', 'zncc_mean', 'bad_sample_frac', 'missing_frac_t',
             'bleach_rfp')

# suspect-component thresholds -------------------------------------------------------------
# QC traces that indicate ARTIFACTS when a component's (high-passed) time course follows them.
# global_gfp is the population sensor signal itself and bleach_rfp a pure trend: info only.
ARTIFACT_QC = ('global_rfp', 'zncc_mean', 'bad_sample_frac', 'missing_frac_t')

SUSPECT = {
    'qc_abs_r': 0.4,          # |corr| of a high-passed time course with an artifact QC trace
    'edge_ratio': 0.6,        # weighted distance-to-boundary / mean distance (low = edge-dominated)
    'instability_r': 0.4,     # spatial corr of |map| (SNR units) with the RFP-instability map
    'split_half_r': 0.5,      # split-half spatial reproducibility below this
    'bootstrap_r': 0.5,       # bootstrap stability below this
}


@dataclass
class DimRedConfig:
    """Everything a standard run needs; saved with every result."""
    run: str = 'default'
    # ---- data
    signal: str = 'dRR0_filtered'           # 'dRR0_filtered' | 'dRR0'
    pool: Tuple[int, int, int] = (1, 1, 1)  # extra (z, y, x) pooling of the preprocessed grid
    scaling: str = 'noise'                  # 'noise' | 'none' | 'zscore'
    epoch_weighting: str = 'union'          # 'union' (default) | 'none' | 'equal_samples' | 'equal_variance'
    window: str = 'all'                     # 'all' | 'pre' | 'post'
    guard_s: float = 0.0                    # +/- guard around the encounter -> 'transition'
    min_finite: float = 0.9                 # min finite fraction (good frames) per voxel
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
    # ---- methods
    ica_restarts: int = 10
    parcel_ks: Tuple[int, ...] = (25, 50, 100, 200, 400, 800)
    n_parcels: Optional[int] = None         # None -> chosen from the sweep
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
