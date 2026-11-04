# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/behavior/analysis.py
# Verbatim legacy code; reads preprocessed.zarr + nir + quantified_roi.csv (ROI-first ridge toolkit). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
behavior.analysis
=================
Constants, parameters, and functions for relating freely-moving C. elegans
behavior to simultaneously acquired extracellular 5-HT (GRAB-type) imaging.

Design notes
------------
* Imaging data (`proc.dRR0_filtered`) is BINNED (Z x 1, H x 3, W x 3).
  Manually drawn ROIs (`roi.tif`) are at FULL resolution. `bin_label_volume`
  maps labels into the binned grid via fractional block occupancy, so an ROI
  boundary voxel never silently claims a whole binned voxel.
* All statistics use contiguous-block CV with an embargo gap and
  circular-shift nulls, because both signals are strongly autocorrelated.
* Per-ROI models are the primary test (few channels -> high SNR, honest FDR);
  the pixelwise map is a localization follow-up.

"""
from __future__ import annotations

import os
import glob
import json
import warnings
import contextlib
from dataclasses import dataclass, field, fields, asdict
from io import StringIO
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy import stats
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, binary_closing,
                           binary_dilation, binary_fill_holes)
from scipy.signal import savgol_filter

try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except Exception:                                    # pragma: no cover
    _HAS_JOBLIB = False

try:
    from tqdm.auto import tqdm
except Exception:                                    # pragma: no cover
    def tqdm(x, **kw):
        return x

__all__ = [n for n in dir() if not n.startswith('_')]  # replaced at EOF


# ===========================================================================
# 1. CONSTANTS
# ===========================================================================
LABEL_COLORS: Dict[str, str] = {
    'procorpus': '#F94144', 'metacorpus': '#FF9129', 'isthmus': '#F3BD3E',
    'terminal_bulb': '#FFD981', 'nerve_ring': '#90BE6D',
    'ventral_nerve_cord': '#43AA8B', 'dorsal_nerve_cord': '#3275a8',
}
#: short-form / lower-case aliases resolve to the canonical long name
ROI_ALIASES: Dict[str, str] = {
    'pc': 'procorpus', 'mc': 'metacorpus', 'im': 'isthmus',
    'tb': 'terminal_bulb', 'nr': 'nerve_ring',
    'vnc': 'ventral_nerve_cord', 'dnc': 'dorsal_nerve_cord',
}
#: anterior -> posterior, used to order ROI axes in every figure
ROI_ORDER: Tuple[str, ...] = ('procorpus', 'metacorpus', 'isthmus', 'terminal_bulb',
                              'nerve_ring', 'ventral_nerve_cord', 'dorsal_nerve_cord')

FALLBACK_COLORS = ['#17becf', '#bcbd22', '#7f7f7f', '#aec7e8', '#ffbb78', '#98df8a']

C_SIGNAL, C_BEH, C_AR, C_ARBEH, C_DEC, C_DERIV = \
    '#41AF5B', '#E2711D', 'crimson', '#2C7FB8', '#7B3294', 'purple'


def _cmap(name: str, bad: str = 'black'):
    cm = plt.get_cmap(name).copy()
    cm.set_bad(bad)
    return cm


CMAP_R2, CMAP_DIV, CMAP_LAG = _cmap('magma'), _cmap('RdBu_r'), _cmap('coolwarm')


def canonical_roi_name(label: str) -> str:
    """Map a short/long/odd-case ROI label onto its canonical long name."""
    s = str(label).strip()
    return ROI_ALIASES.get(s.lower(), s.lower() if s.lower() in LABEL_COLORS else s)


def roi_color(label: str, fallback_idx: int = 0) -> str:
    """Hex color for an ROI label, tolerant of aliases and unknown labels."""
    key = canonical_roi_name(label)
    if key in LABEL_COLORS:
        return LABEL_COLORS[key]
    return FALLBACK_COLORS[fallback_idx % len(FALLBACK_COLORS)]


def sort_rois(names: Sequence[str]) -> List[str]:
    """Anterior->posterior ordering; unknown names appended alphabetically."""
    known = [n for n in ROI_ORDER if n in {canonical_roi_name(x) for x in names}]
    lut = {canonical_roi_name(n): n for n in names}
    out = [lut[k] for k in known]
    return out + sorted([n for n in names if n not in out])


# ===========================================================================
# 2. PARAMETERS
# ===========================================================================
@dataclass
class Config:
    """All tunable parameters. Override from the CLI via ``config_from_args``."""

    # ---- geometry / ROI mapping -------------------------------------------
    bin_factors: Optional[Tuple[int, int, int]] = None   # (z,y,x); None -> infer
    voxel_um: Tuple[float, float, float] = (3.0, 1.0, 1.0)   # unbinned z,y,x
    roi_min_occupancy: float = 0.25   # binned voxel joins ROI if >= this fraction
    roi_exclusive: bool = True        # winner-take-all when ROIs compete
    roi_min_pixels: int = 5           # drop ROIs smaller than this after masking
    roi_reduce: str = 'mean'          # 'mean' | 'median' voxel reduction per ROI

    # ---- pixel mask / smoothing (support-preserving) ----------------------
    spatial_sigma_px: float = 0.0
    min_finite_frac_pre: float = 0.50
    min_finite_frac: float = 0.50
    fill_gap_s: float = 3.0
    mask_close_px: int = 1
    mask_fill_holes: bool = True
    mask_z_reduce: str = 'any'        # 'any' is the only MIP-consistent choice
    temporal_sigma_s: float = 0.0

    # ---- detrending -------------------------------------------------------
    detrend: bool = False
    detrend_win_s: float = 150.0
    detrend_quantile: float = 0.50

    # ---- behavior features ------------------------------------------------
    n_posture_pcs: int = 4
    head_segments: int = 10
    rev_threshold: float = 0.2
    deriv_win_s: float = 3.0

    # ---- design matrix ----------------------------------------------------
    lag_min_s: float = -6.0           # negative lag = signal LEADS behavior
    lag_max_s: float = 15.0           # positive lag = behavior LEADS signal
    n_lag_basis: int = 9

    # ---- cross-validation -------------------------------------------------
    n_folds: int = 3#6
    embargo_s: float = 5.0
    inner_folds: int = 3
    alphas: np.ndarray = field(default_factory=lambda: np.logspace(-1, 6, 22))
    ar_order_s: float = 1.0

    # ---- nulls ------------------------------------------------------------
    n_shuffles_global: int = 10#100
    n_shuffles_roi: int = 10#200
    n_shuffles_pixel: int = 10#100
    n_shuffles_decoder: int = 10#60
    min_shift_s: float = 45.0
    n_jobs: int = 1

    # ---- decoding ---------------------------------------------------------
    n_signal_pcs: int = 25

    # ---- time-resolved analysis ------------------------------------------
    window_s: float = 50.0
    step_s: float = 10.0

    # ---- analysis window / misc ------------------------------------------
    pre_encounter_s: float = 0.0      # seconds before encounter to include
    decode_targets: Tuple[str, ...] = ('velocity', 'speed', 'head_angle',
                                       'mean_curv', 'pumping')
    seed: int = 0
    dtype: str = 'float32'
    fig_dir: Optional[str] = None
    save_figs: bool = True
    fig_dpi: int = 160

    # ---- convenience ------------------------------------------------------
    def update(self, **kw) -> 'Config':
        for k, v in kw.items():
            if v is None:
                continue
            if not hasattr(self, k):
                raise KeyError(f'unknown Config field: {k}')
            setattr(self, k, v)
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d['alphas'] = np.asarray(self.alphas).tolist()
        return d

    def save(self, path: str) -> None:
        with open(path, 'w') as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @property
    def rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)


def add_config_arguments(parser, cfg: Optional[Config] = None):
    """Attach one ``--flag`` per scalar Config field (dashes for underscores)."""
    cfg = cfg or Config()
    for f in fields(cfg):
        val = getattr(cfg, f.name)
        if isinstance(val, (list, tuple, np.ndarray)) or val is None:
            parser.add_argument(f'--{f.name.replace("_", "-")}', default=None,
                                type=str, help=f'{f.name} (repr/JSON, default={val})')
        elif isinstance(val, bool):
            parser.add_argument(f'--{f.name.replace("_", "-")}', default=None,
                                type=lambda s: str(s).lower() in ('1', 'true', 'yes'),
                                help=f'{f.name} (default={val})')
        else:
            parser.add_argument(f'--{f.name.replace("_", "-")}', default=None,
                                type=type(val), help=f'{f.name} (default={val})')
    return parser


def config_from_args(args, cfg: Optional[Config] = None) -> Config:
    """Apply argparse namespace onto a Config (JSON-parsing sequence fields)."""
    cfg = cfg or Config()
    for f in fields(cfg):
        v = getattr(args, f.name, None)
        if v is None:
            continue
        cur = getattr(cfg, f.name)
        if isinstance(cur, (list, tuple, np.ndarray)) or cur is None:
            with contextlib.suppress(Exception):
                v = json.loads(v)
            if isinstance(v, list) and f.name == 'alphas':
                v = np.asarray(v, float)
            elif isinstance(v, list):
                v = tuple(v)
        setattr(cfg, f.name, v)
    return cfg


# ===========================================================================
# 3. GENERIC NUMERICS
# ===========================================================================
@contextlib.contextmanager
def _quiet():
    """Silence all-NaN / degenerate-slice RuntimeWarnings inside a block."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        with np.errstate(all='ignore'):
            yield


def nanzscore(x, axis=0):
    x = np.asarray(x, float)
    mu = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, keepdims=True)
    return (x - mu) / (sd + 1e-12)


def r2_score(y_true, y_pred, min_n: int = 10):
    """Vectorized R^2 over columns, NaN-safe. Scalar in -> scalar out."""
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    single = yt.ndim == 1
    if single:
        yt, yp = yt[:, None], yp[:, None]
    ok = np.isfinite(yt) & np.isfinite(yp)
    with _quiet():
        YT, YP = np.where(ok, yt, np.nan), np.where(ok, yp, np.nan)
        mu = np.nanmean(YT, 0)
        sst = np.nansum((YT - mu) ** 2, 0)
        sse = np.nansum((YT - YP) ** 2, 0)
        out = 1.0 - sse / sst
    out = np.where((ok.sum(0) < min_n) | ~(sst > 0), np.nan, out)
    return float(out[0]) if single else out


def rolling_quantile_baseline(x, win_samples: int, q: float = 0.5):
    win = max(3, int(win_samples) | 1)
    return pd.Series(np.asarray(x, float)).rolling(
        win, center=True, min_periods=1).quantile(q).to_numpy()


def savgol_safe(x, win_s: float, dt: float, deriv: int = 0, poly: int = 2):
    """Savitzky-Golay (optional derivative) robust to NaNs and short windows."""
    x = np.asarray(x, float)
    n = max(poly + 2, int(round(win_s / dt)) | 1)
    n = min(n, (len(x) - 1) | 1)
    xi = pd.Series(x).interpolate(limit_direction='both').to_numpy()
    y = savgol_filter(xi, n, poly, deriv=deriv, delta=dt, mode='interp')
    return np.where(np.isfinite(x), y, np.nan)


def acf(x, nlag: int):
    x = np.nan_to_num(np.asarray(x, float) - np.nanmean(x))
    a = np.correlate(x, x, 'full')[len(x) - 1:]
    return a[:nlag] / (a[0] + 1e-12)


def bh_fdr(p):
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    n = pv.size
    qv = np.empty(n)
    qv[order] = np.minimum.accumulate(
        (pv[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    q[ok] = np.clip(qv, 0, 1)
    return q


def empirical_p(obs: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def stars(q: float) -> str:
    if not np.isfinite(q):
        return ''
    return '***' if q < 1e-3 else '**' if q < 1e-2 else '*' if q < 0.05 else 'ns'


def detect_onsets(state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rising / falling edges of a boolean state vector."""
    s = np.asarray(state).astype(int)
    d = np.diff(s)
    return np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1


def circshift_rows(X, k):
    return np.roll(X, int(k), axis=0)


# ===========================================================================
# 4. I/O
# ===========================================================================
@dataclass
class Session:
    out_dir: str
    nir_dir: str
    qc_dir: str
    beh: object = None
    encounter_frame: int = 0
    encounter_time_s: float = np.nan
    picks: Optional[pd.DataFrame] = None
    qc_traces: Optional[pd.DataFrame] = None
    quantified_roi: Optional[pd.DataFrame] = None


def load_session(out_dir: str, load_behavior_fn, cfg: Config) -> Session:
    """Load behavior (nir), encounter metadata, QC picks and reference traces."""
    nir_dir, qc_dir = os.path.join(out_dir, 'nir'), os.path.join(out_dir, 'qc')
    beh = load_behavior_fn(
        os.path.join(nir_dir, 'nir_rez.h5'),
        os.path.join(nir_dir, 'sync_results.h5'),
        os.path.join(nir_dir, 'nir_params.json'),
        pumps_path=os.path.join(nir_dir, 'pumps.csv'))

    with open(os.path.join(qc_dir, 'encounter.json')) as fh:
        enc = json.load(fh)

    picks, traces = load_qc_traces(os.path.join(qc_dir, 'qc_traces.csv'))
    qroi_path = os.path.join(out_dir, 'quantified_roi.csv')
    qroi = pd.read_csv(qroi_path) if os.path.exists(qroi_path) else None

    return Session(out_dir=out_dir, nir_dir=nir_dir, qc_dir=qc_dir, beh=beh,
                   encounter_frame=int(enc['confocal_volume']),
                   encounter_time_s=float(enc['confocal_time_s']),
                   picks=picks, qc_traces=traces, quantified_roi=qroi)


def load_qc_traces(path: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Split the two tables embedded in ``qc_traces.csv`` (picks + time series)."""
    if not os.path.exists(path):
        return None, None
    pick_lines, ts_lines = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('# QC picks export'):
                continue
            if line.startswith('# pick_name'):
                pick_lines.append(line.lstrip('# ').strip())
            elif line.startswith('v') and not line.startswith('t_volume'):
                pick_lines.append(line.strip())
            elif line.startswith('t_volume') or (ts_lines and line.strip()):
                ts_lines.append(line.strip())
    picks = pd.read_csv(StringIO('\n'.join(pick_lines))) if pick_lines else None
    traces = pd.read_csv(StringIO('\n'.join(ts_lines))) if ts_lines else None
    return picks, traces


def load_roi(input_dir: str, fname: str = 'roi.tif'):
    """Load the manually labelled ROI volume and its ImageJ slice labels."""
    import tifffile
    roi_path = os.path.join(input_dir, fname)
    roi = tifffile.imread(roi_path)
    with tifffile.TiffFile(roi_path) as tif:
        meta = tif.imagej_metadata or {}
    labels = meta.get('Labels', None)
    return np.asarray(roi), normalize_roi_labels(roi, labels)


def load_fixed(input_dir: str, channel: int = 1):
    """Load the ``fixed_XXXX*.tif`` reference volume used for ROI drawing."""
    import tifffile
    hits = sorted(glob.glob(os.path.join(
        input_dir, 'fixed_[0-9][0-9][0-9][0-9]*.tif')))
    if not hits:
        raise FileNotFoundError(f'no fixed_XXXX*.tif in {input_dir}')
    vol = tifffile.imread(hits[0])
    return vol[:, channel, :, :] if vol.ndim == 4 else vol


def normalize_roi_labels(roi, labels) -> List[str]:
    """
    ImageJ stores one label per SLICE, so the raw list is usually longer than
    the number of ROIs and contains repeats/empties. Return a list of length
    ``roi.max()`` where ``out[v-1]`` names label value ``v``.
    """
    n = int(np.nanmax(roi)) if np.size(roi) else 0
    if labels is None:
        return [f'roi_{i + 1}' for i in range(n)]
    seen, uniq = set(), []
    for s in labels:
        s = str(s).strip()
        if not s or s.lower() in ('none', 'nan') or s in seen:
            continue
        seen.add(s)
        uniq.append(s)
    if len(uniq) < n:
        uniq += [f'roi_{i + 1}' for i in range(len(uniq), n)]
    return [canonical_roi_name(s) for s in uniq[:n]]


def savefig(fig, name: str, cfg: Config):
    """Save (optionally) and always return the figure for notebook display."""
    if cfg.save_figs and cfg.fig_dir:
        os.makedirs(cfg.fig_dir, exist_ok=True)
        fig.savefig(os.path.join(cfg.fig_dir, f'{name}.png'),
                    dpi=cfg.fig_dpi, bbox_inches='tight')
    return fig


# ===========================================================================
# 5. ROI <-> BINNED-GRID MAPPING
# ===========================================================================
@dataclass
class RoiSet:
    labels: List[str]                       # canonical names, ROI order
    roi_full: np.ndarray                    # (Zf,Hf,Wf) int labels, full res
    roi_binned: np.ndarray                  # (Z,H,W)   int labels, binned grid
    occupancy: np.ndarray                   # (n_roi,Z,H,W) fractional occupancy
    masks3d: Dict[str, np.ndarray]          # name -> (Z,H,W) bool
    masks2d: Dict[str, np.ndarray]          # name -> (H,W)   bool (MIP-consistent)
    bin_factors: Tuple[int, int, int]
    voxel_um_binned: Tuple[float, float, float]
    validation: pd.DataFrame = None


def infer_bin_factors(full_shape, binned_shape) -> Tuple[int, int, int]:
    """Integer binning factors mapping full-res -> binned voxel grid."""
    f = tuple(max(1, int(round(a / b))) for a, b in zip(full_shape, binned_shape))
    return f  # e.g. (1, 3, 3)


def _block_mean(mask: np.ndarray, factors, target_shape) -> np.ndarray:
    """Mean of a binary volume over non-overlapping blocks (crop/pad to fit)."""
    fz, fy, fx = factors
    tz, ty, tx = target_shape
    need = (tz * fz, ty * fy, tx * fx)
    m = np.zeros(need, np.float32)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(mask.shape, need))
    m[sl] = mask[sl]
    return m.reshape(tz, fz, ty, fy, tx, fx).mean(axis=(1, 3, 5))


def bin_label_volume(roi_full, labels, binned_shape, cfg: Config) -> RoiSet:
    """
    Map full-resolution ROI labels onto the binned imaging grid.

    For each label we compute the *fraction* of the binned voxel it occupies.
    A binned voxel is assigned to the label with the highest occupancy provided
    that occupancy >= ``cfg.roi_min_occupancy`` (winner-take-all if
    ``cfg.roi_exclusive``, otherwise masks may overlap).
    """
    roi_full = np.asarray(roi_full)
    factors = tuple(cfg.bin_factors) if cfg.bin_factors else \
        infer_bin_factors(roi_full.shape, binned_shape)

    n_roi = len(labels)
    occ = np.zeros((n_roi,) + tuple(binned_shape), np.float32)
    for i in range(n_roi):
        occ[i] = _block_mean((roi_full == (i + 1)), factors, binned_shape)

    best = np.argmax(occ, 0)
    bestv = np.max(occ, 0)
    roi_binned = np.where(bestv >= cfg.roi_min_occupancy, best + 1, 0).astype(np.int16)

    masks3d, masks2d = {}, {}
    for i, name in enumerate(labels):
        if cfg.roi_exclusive:
            m3 = roi_binned == (i + 1)
        else:
            m3 = occ[i] >= cfg.roi_min_occupancy
        # z-MIP consistency: a column is in the ROI if ANY z-plane is
        m2 = m3.any(axis=0)
        masks3d[name], masks2d[name] = m3, m2

    vox_um_binned = tuple(v * f for v, f in zip(cfg.voxel_um, factors))
    rs = RoiSet(labels=list(labels), roi_full=roi_full, roi_binned=roi_binned,
                occupancy=occ, masks3d=masks3d, masks2d=masks2d,
                bin_factors=factors, voxel_um_binned=vox_um_binned)
    rs.validation = validate_roi_binning(rs, cfg)
    return rs


def restrict_roi_masks(rs: RoiSet, pix_mask: np.ndarray, cfg: Config) -> RoiSet:
    """Intersect 2-D ROI masks with the valid-pixel mask; drop tiny ROIs."""
    keep, masks2d = [], {}
    for name in rs.labels:
        m = rs.masks2d[name] & pix_mask
        if m.sum() >= cfg.roi_min_pixels:
            masks2d[name], _ = m, keep.append(name)
        else:
            print(f'  [roi] dropping {name}: only {int(m.sum())} valid pixels')
    rs.masks2d = masks2d
    rs.labels = sort_rois(keep)
    return rs


def validate_roi_binning(rs: RoiSet, cfg: Config) -> pd.DataFrame:
    """
    Quantitative check that the binned ROIs faithfully represent the drawn ones.

    * ``recall``  : fraction of original voxels covered by the upsampled mask
    * ``iou``     : intersection-over-union after nearest-neighbour upsampling
    * ``vox_ratio``: binned voxels vs expected (n_full / prod(factors))
    * ``centroid_shift_um``: |centroid(full) - centroid(binned)| in microns
    """
    fz, fy, fx = rs.bin_factors
    rows = []
    for i, name in enumerate(rs.labels if len(rs.labels) == rs.occupancy.shape[0]
                             else rs.labels):
        full = rs.roi_full == (i + 1)
        binned = rs.roi_binned == (i + 1)
        up = np.kron(binned, np.ones((fz, fy, fx), bool))
        sl = tuple(slice(0, min(a, b)) for a, b in zip(full.shape, up.shape))
        f_c, u_c = full[sl], up[sl]
        inter = np.logical_and(f_c, u_c).sum()
        union = np.logical_or(f_c, u_c).sum()
        cf = np.array(np.nonzero(full)).mean(1) if full.any() else np.full(3, np.nan)
        cb = np.array(np.nonzero(binned)).mean(1) if binned.any() else np.full(3, np.nan)
        cb_full = cb * np.array(rs.bin_factors) + (np.array(rs.bin_factors) - 1) / 2
        shift = np.abs(cf - cb_full) * np.array(cfg.voxel_um)
        occ = rs.occupancy[i]
        rows.append(dict(
            roi=name, n_vox_full=int(full.sum()), n_vox_binned=int(binned.sum()),
            n_px_2d=int(rs.masks2d[name].sum()),
            expected_binned=full.sum() / (fz * fy * fx),
            vox_ratio=binned.sum() / max(1e-9, full.sum() / (fz * fy * fx)),
            recall=inter / max(1, full.sum()), iou=inter / max(1, union),
            mean_occupancy=float(occ[binned].mean()) if binned.any() else np.nan,
            frac_boundary=float(np.mean((occ > 0) & (occ < 1))),
            centroid_shift_um=float(np.linalg.norm(shift)),
        ))
    df = pd.DataFrame(rows).set_index('roi')
    return df


# ===========================================================================
# 6. SIGNAL PREPROCESSING (support-preserving mask + smoothing)
# ===========================================================================
@dataclass
class Imaging:
    mip: np.ndarray                 # (T,H,W) smoothed z-MIP, NaN outside mask
    mip_raw: np.ndarray             # (T,H,W) raw z-MIP
    ref: np.ndarray                 # (H,W) anatomy (mean RFP)
    pix_mask: np.ndarray            # (H,W) bool, final valid pixels
    support: np.ndarray
    data_support: np.ndarray
    vm_any: Optional[np.ndarray]
    vm_majority: Optional[np.ndarray]
    finite_frac_raw: np.ndarray
    Ypix: np.ndarray                # (T,n_pix) analysis pixels (detrended if on)
    Ypix_raw: np.ndarray
    pix_std: np.ndarray
    t: np.ndarray                   # (T,) seconds from recording start
    dt: float
    T: int
    enc_idx: int
    win_mask: np.ndarray            # (T,) bool analysis window
    g_raw: np.ndarray               # bulk mean over valid pixels
    g_base: np.ndarray
    g_det: np.ndarray
    g_deriv: np.ndarray


def zmip(data4d) -> np.ndarray:
    with _quiet():
        return np.nanmax(np.asarray(data4d), axis=1).astype(float)


def reduce_valid_mask_to_hw(vm, T, Z, H, W, z_reduce='any', min_time_frac=0.5):
    """Collapse a (H,W)/(Z,H,W)/(T,H,W)/(T,Z,H,W) validity mask to (H,W)."""
    vm = np.asarray(vm)
    b = (np.isfinite(vm) & (np.nan_to_num(vm, nan=0.0) > 0.5)
         if vm.dtype.kind == 'f' else vm.astype(bool))

    def cz(x, axis):
        return x.any(axis=axis) if z_reduce == 'any' else (x.mean(axis=axis) > 0.5)

    if b.ndim == 2:
        return b
    if b.ndim == 4:
        return cz(b[:T], 1).mean(0) >= min_time_frac
    if b.ndim == 3:
        if b.shape[0] == Z and Z != T:
            return cz(b, 0)
        if b.shape[0] == T:
            return b[:T].mean(0) >= min_time_frac
        return cz(b, 0)
    raise ValueError(f'unhandled valid_mask ndim={b.ndim}')


def nan_gaussian_in_support(frame, sigma, support, ):
    """NaN-aware Gaussian smoothing that CANNOT erode ``support``."""
    if sigma <= 0:
        return np.where(support, np.asarray(frame, float), np.nan)
    m = (np.isfinite(frame) & support).astype(float)
    f0 = np.where(m > 0, np.nan_to_num(frame, nan=0.0), 0.0)
    num = gaussian_filter(f0, sigma, mode='constant', cval=0.0)
    den = gaussian_filter(m, sigma, mode='constant', cval=0.0)
    out = np.full(np.shape(frame), np.nan, float)
    ok = den > 1e-8
    out[ok] = num[ok] / den[ok]
    out[~support] = np.nan
    return out


def smooth_stack_in_support(stack, sigma, support):
    if sigma <= 0:
        return np.where(support[None], stack, np.nan)
    return np.stack([nan_gaussian_in_support(f, sigma, support) for f in stack])


def fill_time_gaps(Y, max_gap_samples: int):
    """Interpolate short interior temporal gaps per column, then limited edge fill."""
    if max_gap_samples < 1:
        return Y
    df = pd.DataFrame(Y).interpolate(axis=0, method='linear',
                                     limit=int(max_gap_samples), limit_area='inside')
    return df.ffill(axis=0, limit=int(max_gap_samples)) \
             .bfill(axis=0, limit=int(max_gap_samples)).to_numpy()


def tidy_mask(mask, close_px=1, fill_holes=True):
    """Seal pinholes / interior holes without moving the outer boundary."""
    m = mask.copy()
    if close_px:
        k = np.ones((2 * close_px + 1,) * 2, bool)
        m = binary_closing(m, structure=k)
    if fill_holes:
        m = binary_fill_holes(m)
    return m & (mask | binary_dilation(mask, iterations=max(1, close_px)))


def align_length(beh, n_img: int) -> int:
    """Common number of frames across imaging and every behavior stream."""
    cand = [n_img, len(beh.confocal_time), len(beh.velocity_confocal),
            len(beh.reversals_confocal), len(beh.angle_matrix_confocal)]
    with contextlib.suppress(Exception):
        cand.append(len(beh.pumping_rate_confocal))
    return int(min(cand))


def prepare_imaging(proc, sess: Session, cfg: Config) -> Imaging:
    """z-MIP -> support mask -> gap fill -> pixel matrix -> detrend + targets."""
    mip_raw = zmip(proc.dRR0_filtered)
    Tfull, H, W = mip_raw.shape
    Z = proc.dRR0_filtered.shape[1]
    T = align_length(sess.beh, Tfull)
    mip_raw = mip_raw[:T]
    print(f'[img] z-MIP (T,H,W)={mip_raw.shape}  Z={Z}  aligned T={T}')

    finite_frac = np.isfinite(mip_raw).mean(0)
    data_support = finite_frac >= cfg.min_finite_frac_pre

    vm = getattr(proc, 'valid_mask', None)
    vm_any = vm_maj = None
    if vm is not None:
        vm_any = reduce_valid_mask_to_hw(vm, T, Z, H, W, 'any', cfg.min_finite_frac_pre)
        vm_maj = reduce_valid_mask_to_hw(vm, T, Z, H, W, 'mean', cfg.min_finite_frac_pre)
        print(f'[img] valid_mask ANY-over-z keeps {vm_any.sum()} px '
              f'(majority would keep {vm_maj.sum()}; '
              f'{vm_any.sum() - vm_maj.sum()} recovered)')
        support = data_support & vm_any
    else:
        support = data_support.copy()

    support = tidy_mask(support, cfg.mask_close_px, cfg.mask_fill_holes)
    support &= data_support | binary_dilation(data_support, iterations=1)
    mip = smooth_stack_in_support(mip_raw, cfg.spatial_sigma_px, support)
    lost = support.sum() - np.isfinite(mip).any(0).sum()
    print(f'[img] support={support.sum()} px; pixels lost to smoothing={lost} (must be 0)')

    t = np.asarray(sess.beh.confocal_time[:T], float)
    t = t - t[0]
    dt = float(np.nanmedian(np.diff(t)))

    Y = mip[:, support]
    Y = fill_time_gaps(Y, int(round(cfg.fill_gap_s / dt)))
    col_ok = ((np.isfinite(Y).mean(0) >= cfg.min_finite_frac) &
              np.isfinite(np.nanstd(Y, 0)) & (np.nanstd(Y, 0) > 0))
    pix_mask = np.zeros((H, W), bool)
    pix_mask.ravel()[np.flatnonzero(support.ravel())[col_ok]] = True
    Ypix_raw = np.ascontiguousarray(Y[:, col_ok], dtype=cfg.dtype)
    print(f'[img] final valid pixels: {pix_mask.sum()} / {H * W} '
          f'({100 * pix_mask.sum() / (H * W):.1f}%)')

    if cfg.temporal_sigma_s > 0:
        sg = cfg.temporal_sigma_s / dt
        Ypix_raw = np.column_stack([
            gaussian_filter1d(pd.Series(Ypix_raw[:, i]).interpolate(
                limit_direction='both').to_numpy(), sg, mode='nearest')
            for i in range(Ypix_raw.shape[1])]).astype(cfg.dtype)

    win = int(round(cfg.detrend_win_s / dt))
    if cfg.detrend:
        base = np.column_stack([
            rolling_quantile_baseline(Ypix_raw[:, i], win, cfg.detrend_quantile)
            for i in range(Ypix_raw.shape[1])]).astype(cfg.dtype)
        Ypix = (Ypix_raw - base).astype(cfg.dtype)
    else:
        Ypix = Ypix_raw.copy()

    with _quiet():
        g_raw = np.nanmean(Ypix_raw, 1).astype(float)
        pix_std_v = np.nanstd(Ypix_raw, 0)
    g_base = rolling_quantile_baseline(g_raw, win, cfg.detrend_quantile)
    g_det = g_raw - g_base
    g_deriv = savgol_safe(g_det, cfg.deriv_win_s, dt, deriv=1)

    enc_idx = int(min(sess.encounter_frame, T - 1))
    start = max(0, enc_idx - int(round(cfg.pre_encounter_s / dt)))
    win_mask = np.zeros(T, bool)
    win_mask[start:] = True
    print(f'[img] analysis window: {win_mask.sum()}/{T} frames '
          f'({win_mask.sum() * dt:.0f} s) from t={t[start]:.1f}s')

    with _quiet():
        ref = np.nanmean(np.asarray(proc.rfp_ref), axis=0)
    pix_std = np.full((H, W), np.nan)
    pix_std[pix_mask] = pix_std_v

    return Imaging(mip=mip, mip_raw=mip_raw, ref=ref, pix_mask=pix_mask,
                   support=support, data_support=data_support, vm_any=vm_any,
                   vm_majority=vm_maj, finite_frac_raw=finite_frac,
                   Ypix=Ypix, Ypix_raw=Ypix_raw, pix_std=pix_std, t=t, dt=dt, T=T,
                   enc_idx=enc_idx, win_mask=win_mask, g_raw=g_raw, g_base=g_base,
                   g_det=g_det, g_deriv=g_deriv)


# ===========================================================================
# 7. ROI TRACE EXTRACTION
# ===========================================================================
def extract_masked_means(data, masks: Dict[str, np.ndarray], chunk: int = 32,
                         reduce: str = 'mean') -> pd.DataFrame:
    """
    Mean (or median) of ``data`` inside each mask, chunked over time.

    ``data`` may be (T,H,W) or (T,Z,H,W); masks must match ``data.shape[1:]``.
    """
    names = list(masks)
    idx = {k: np.flatnonzero(np.asarray(masks[k]).ravel()) for k in names}
    T = data.shape[0]
    out = {k: np.full(T, np.nan) for k in names}
    fn = np.nanmedian if reduce == 'median' else np.nanmean
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        blk = np.asarray(data[t0:t1], dtype=np.float32).reshape(t1 - t0, -1)
        with _quiet():
            for k in names:
                out[k][t0:t1] = fn(blk[:, idx[k]], axis=1)
    return pd.DataFrame(out)


def extract_roi_traces(proc, img: Imaging, rs: RoiSet, cfg: Config
                       ) -> Dict[str, pd.DataFrame]:
    """
    Two per-ROI trace flavours:

    ``vox`` : mean over the 3-D binned ROI voxels (comparable to quantified_roi.csv)
    ``mip`` : mean over the 2-D ROI footprint of the z-MIP (comparable to mip_1d)
    """
    m3 = {k: rs.masks3d[k] for k in rs.labels if k in rs.masks3d}
    vox = extract_masked_means(proc.dRR0_filtered[:img.T], m3,
                               reduce=cfg.roi_reduce)
    mip = extract_masked_means(img.mip, {k: rs.masks2d[k] for k in rs.labels},
                               reduce=cfg.roi_reduce)
    order = [c for c in sort_rois(list(vox.columns))]
    return dict(vox=vox[order], mip=mip[[c for c in order if c in mip]])


def detrend_traces(traces: pd.DataFrame, dt: float, cfg: Config) -> pd.DataFrame:
    win = int(round(cfg.detrend_win_s / dt))
    return pd.DataFrame(
        {c: traces[c].to_numpy() -
            rolling_quantile_baseline(traces[c].to_numpy(), win, cfg.detrend_quantile)
         for c in traces.columns}, index=traces.index)


def compare_roi_traces(extracted: pd.DataFrame, reference: Optional[pd.DataFrame]
                       ) -> Optional[pd.DataFrame]:
    """Correlate our ROI traces against ``quantified_roi.csv`` (ground truth)."""
    if reference is None:
        return None
    ref = reference.rename(columns={c: canonical_roi_name(c) for c in reference.columns})
    rows = []
    n = min(len(extracted), len(ref))
    for c in extracted.columns:
        if c not in ref.columns:
            continue
        a, b = extracted[c].to_numpy()[:n], ref[c].to_numpy()[:n]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            continue
        rows.append(dict(roi=c, r=stats.pearsonr(a[m], b[m])[0],
                         rmse=float(np.sqrt(np.mean((a[m] - b[m]) ** 2))),
                         bias=float(np.mean(a[m] - b[m])),
                         scale=float(np.nanstd(a[m]) / (np.nanstd(b[m]) + 1e-12))))
    return pd.DataFrame(rows).set_index('roi') if rows else None


# ===========================================================================
# 8. BEHAVIOR FEATURES
# ===========================================================================
def behavior_dataframe(beh, T: int, cfg: Config) -> pd.DataFrame:
    """Tidy per-frame behavior table aligned to the confocal clock."""
    t = np.asarray(beh.confocal_time[:T], float)
    ang = np.asarray(beh.angle_matrix_confocal[:T], float)
    vel = np.asarray(beh.velocity_confocal[:T], float)
    with _quiet():
        df = pd.DataFrame(dict(
            time=t - t[0], vel=vel, speed=np.abs(vel),
            reversal=np.asarray(beh.reversals_confocal[:T], float),
            pump_rate=np.asarray(beh.pumping_rate_confocal[:T], float),
            mean_abs_curv=np.nanmean(np.abs(ang), 1),
            head_angle=np.nanmean(ang[:, :cfg.head_segments], 1)))
    df['rev_state'] = (df['reversal'] > cfg.rev_threshold).astype(float)
    return df


def posture_pcs(angles: np.ndarray, n_pcs: int) -> Tuple[np.ndarray, np.ndarray]:
    """'Eigenworm' posture modes from the spline angle matrix."""
    A = pd.DataFrame(np.where(np.isfinite(angles), angles, np.nan)) \
        .interpolate(limit_direction='both').to_numpy()
    A = A - A.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(A, full_matrices=False)
    var = (S ** 2 / np.sum(S ** 2))[:n_pcs] * 100
    return U[:, :n_pcs] * S[:n_pcs], var


def build_features(beh_df: pd.DataFrame, angles: np.ndarray, dt: float,
                   cfg: Config) -> Dict[str, np.ndarray]:
    """Feature bank fed to the encoding models (one 1-D array per feature)."""
    vel = beh_df['vel'].to_numpy()
    head = beh_df['head_angle'].to_numpy()
    F = dict(
        velocity=vel,
        speed=beh_df['speed'].to_numpy(),
        accel=savgol_safe(vel, cfg.deriv_win_s, dt, deriv=1),
        reversal=beh_df['rev_state'].to_numpy(),
        head_angle=head,
        head_angspd=np.abs(savgol_safe(head, 2.0, dt, deriv=1)),
        mean_curv=beh_df['mean_abs_curv'].to_numpy(),
        pumping=beh_df['pump_rate'].to_numpy(),
    )
    pcs, var = posture_pcs(angles, cfg.n_posture_pcs)
    print('[beh] posture PC variance explained:', np.round(var, 1), '%')
    for i in range(pcs.shape[1]):
        F[f'postPC{i + 1}'] = pcs[:, i]
    return F


# ===========================================================================
# 9. DESIGN MATRIX + RIDGE CV
# ===========================================================================
@dataclass
class Design:
    X: np.ndarray                    # (n,F) behavior design, analysis rows only
    names: List[str]
    groups: Dict[str, List[int]]
    rows: np.ndarray                 # indices into the full T axis
    t_rel: np.ndarray                # seconds from encounter
    lag_samples: np.ndarray
    lag_times: np.ndarray
    basis: np.ndarray                # (n_lag, n_basis)
    folds: List[Tuple[np.ndarray, np.ndarray]]
    embargo: int
    dt: float


def raised_cosine_basis(lag_samples, n_basis: int):
    """Smooth, normalized, overlapping bumps tiling the lag axis."""
    lags = np.asarray(lag_samples, float)
    centers = np.linspace(lags.min(), lags.max(), n_basis)
    width = (centers[1] - centers[0]) * 2.0 if n_basis > 1 else max(np.ptp(lags), 1.0)
    B = np.zeros((lags.size, n_basis))
    for j, c in enumerate(centers):
        d = (lags - c) * np.pi / width
        sel = np.abs(d) <= np.pi
        B[sel, j] = 0.5 * (1.0 + np.cos(d[sel]))
    return B / (B.sum(0, keepdims=True) + 1e-12), centers


def lag_matrix(x, lag_samples) -> np.ndarray:
    """(T, n_lag) matrix whose column l is x[t - lag_samples[l]] (NaN outside)."""
    x = np.asarray(x, float)
    T = x.size
    out = np.full((T, len(lag_samples)), np.nan)
    for j, k in enumerate(np.asarray(lag_samples, int)):
        if k == 0:
            out[:, j] = x
        elif k > 0:
            out[k:, j] = x[:-k]
        else:
            out[:k, j] = x[-k:]
    return out


def project_lags(x, B, lag_samples, min_weight: float = 0.999) -> np.ndarray:
    """
    Project a feature onto the lag basis: ONE lag matrix + ONE matmul.
    (The original implementation shifted the array n_basis x n_lag times.)
    """
    L = lag_matrix(x, lag_samples)
    num = np.nan_to_num(L) @ B
    den = np.isfinite(L).astype(float) @ B
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / np.maximum(den, 1e-12)
    return np.where(den >= min_weight, out, np.nan)


def build_design_matrix(features: Dict[str, np.ndarray], B, lag_samples):
    cols, names, groups = [], [], {}
    for name, x in features.items():
        P = project_lags(x, B, lag_samples)
        groups[name] = list(range(len(names), len(names) + P.shape[1]))
        names += [f'{name}__b{j}' for j in range(P.shape[1])]
        cols.append(P)
    return np.concatenate(cols, 1), names, groups


def ar_design(y, order_samples: int) -> np.ndarray:
    return lag_matrix(y, np.arange(1, max(1, order_samples) + 1))


def blocked_folds(n: int, k: int, embargo: int):
    """Contiguous test blocks; training excludes an embargo margin around them."""
    idx = np.arange(n)
    bnds = np.linspace(0, n, k + 1).astype(int)
    folds = []
    for b0, b1 in zip(bnds[:-1], bnds[1:]):
        keep = np.ones(n, bool)
        keep[max(0, b0 - embargo): min(n, b1 + embargo)] = False
        folds.append((idx[keep], idx[b0:b1]))
    return folds


def build_design(img: Imaging, features: Dict[str, np.ndarray], cfg: Config) -> Design:
    dt = img.dt
    lag_samples = np.arange(int(round(cfg.lag_min_s / dt)),
                            int(round(cfg.lag_max_s / dt)) + 1)
    B, _ = raised_cosine_basis(lag_samples, cfg.n_lag_basis)
    Xfull, names, groups = build_design_matrix(features, B, lag_samples)

    ar_g = ar_design(img.g_det, int(round(cfg.ar_order_s / dt)))
    row_ok = (np.all(np.isfinite(Xfull), 1) & np.all(np.isfinite(ar_g), 1)
              & np.isfinite(img.g_det) & np.isfinite(img.g_deriv) & img.win_mask)
    rows = np.flatnonzero(row_ok)
    embargo = int(round(cfg.embargo_s / dt))
    print(f'[design] {Xfull.shape[1]} columns '
          f'({len(features)} features x {cfg.n_lag_basis} basis fns); '
          f'{rows.size} usable rows ({rows.size * dt:.0f} s)')
    return Design(X=Xfull[rows], names=names, groups=groups, rows=rows,
                  t_rel=img.t[rows] - img.t[img.enc_idx], lag_samples=lag_samples,
                  lag_times=lag_samples * dt, basis=B,
                  folds=blocked_folds(rows.size, cfg.n_folds, embargo),
                  embargo=embargo, dt=dt)


def _ridge_paths(Xc, Yc, alphas) -> np.ndarray:
    """Ridge coefficients for every alpha from a single SVD -> (A,F,P)."""
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc
    return np.stack([Vt.T @ ((s / (s ** 2 + a))[:, None] * UtY) for a in alphas])


def cv_ridge(X, Y, folds, alphas, inner_folds: int = 3, embargo: int = 0,
             fixed_alpha: Optional[float] = None, want_coefs: bool = True) -> dict:
    """
    Blocked-CV ridge. Standardization and alpha selection use TRAIN data only.
    ``Y`` may be (T,) or (T,P) — multi-output shares one SVD per fold.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    single = Y.ndim == 1
    if single:
        Y = Y[:, None]
    n, P = Y.shape
    alphas = np.atleast_1d(np.asarray(alphas, float))

    Yhat = np.full((n, P), np.nan)
    r2_fold, coefs, chosen = [], [], []

    for tr, te in folds:
        mtr = np.all(np.isfinite(X[tr]), 1) & np.all(np.isfinite(Y[tr]), 1)
        mte = np.all(np.isfinite(X[te]), 1)
        tr_i, te_i = tr[mtr], te[mte]
        if tr_i.size < 30 or te_i.size < 10:
            continue
        mu, sd = X[tr_i].mean(0), X[tr_i].std(0) + 1e-12
        ymu = np.nanmean(Y[tr_i], 0)
        Xtr, Ytr = (X[tr_i] - mu) / sd, np.nan_to_num(Y[tr_i] - ymu)
        Xte = (X[te_i] - mu) / sd

        if fixed_alpha is None and alphas.size > 1:
            score = np.zeros(alphas.size)
            for itr, ite in blocked_folds(tr_i.size, inner_folds, embargo):
                imu, isd = Xtr[itr].mean(0), Xtr[itr].std(0) + 1e-12
                iymu = Ytr[itr].mean(0)
                Bp = _ridge_paths((Xtr[itr] - imu) / isd, Ytr[itr] - iymu, alphas)
                pred = np.tensordot((Xtr[ite] - imu) / isd, Bp, axes=(1, 1))
                pred = np.moveaxis(pred, 1, 0) + iymu          # (A,n_te,P)
                score += [np.nanmean(r2_score(Ytr[ite], pred[a]))
                          for a in range(alphas.size)]
            a = float(alphas[int(np.argmax(score))])
        else:
            a = float(fixed_alpha if fixed_alpha is not None else alphas[0])
        chosen.append(a)

        Bhat = _ridge_paths(Xtr, Ytr, [a])[0]
        Yhat[te_i] = Xte @ Bhat + ymu
        r2_fold.append(np.atleast_1d(r2_score(Y[te_i], Yhat[te_i])))
        if want_coefs:
            coefs.append(Bhat)

    r2_fold = np.array(r2_fold) if r2_fold else np.full((1, P), np.nan)
    with _quiet():
        res = dict(r2_pooled=np.atleast_1d(r2_score(Y, Yhat)),
                   r2_folds=r2_fold,
                   r2_mean=np.nanmean(r2_fold, 0),
                   r2_sem=np.nanstd(r2_fold, 0, ddof=1) / max(1, np.sqrt(len(r2_fold))),
                   y_pred=Yhat[:, 0] if single else Yhat,
                   coefs=np.nanmean(coefs, 0) if coefs else None,
                   coefs_folds=np.array(coefs) if coefs else None,
                   alphas=np.array(chosen))
    return res


def _shift_range(n: int, dt: float, cfg: Config) -> Tuple[int, int]:
    lo = int(round(cfg.min_shift_s / dt))
    return lo, max(lo + 1, n - lo)


def shift_null_r2(X, Y, folds, alpha, dt, cfg: Config, n_shuffles: int,
                  shift: str = 'X', desc: str = 'shift null') -> np.ndarray:
    """
    Circular-shift null preserving the full autocorrelation of both signals.
    Returns (n_shuffles,) for 1-D Y or (n_shuffles, P) for multi-output Y.
    """
    Yarr = np.asarray(Y, float)
    n = Yarr.shape[0]
    lo, hi = _shift_range(n, dt, cfg)
    rng = np.random.default_rng(cfg.seed + 1)
    ks = rng.integers(lo, hi, size=n_shuffles)

    def one(k):
        Xs, Ys = (circshift_rows(X, k), Yarr) if shift == 'X' \
            else (X, circshift_rows(Yarr, k))
        return cv_ridge(Xs, Ys, folds, [alpha], fixed_alpha=alpha,
                        want_coefs=False)['r2_mean']

    if _HAS_JOBLIB and cfg.n_jobs != 1:
        out = Parallel(n_jobs=cfg.n_jobs, prefer='threads')(
            delayed(one)(int(k)) for k in tqdm(ks, desc=desc, leave=False))
    else:
        out = [one(int(k)) for k in tqdm(ks, desc=desc, leave=False)]
    out = np.array(out)
    return out[:, 0] if out.shape[1] == 1 else out


# ===========================================================================
# 10. ENCODING MODELS
# ===========================================================================
def fit_global_models(des: Design, img: Imaging, cfg: Config) -> dict:
    """
    Bulk-signal encoding: behavior, AR, AR+behavior, and behavior -> d/dt.
    ``dR2_unique`` (AR+beh − AR) is the key number: variance explained by
    behavior beyond the signal's own recent past.
    """
    A, IF, EMB = cfg.alphas, cfg.inner_folds, des.embargo
    y_sig, y_der = img.g_det[des.rows], img.g_deriv[des.rows]
    ar_p = int(round(cfg.ar_order_s / des.dt))
    Xa = ar_design(img.g_det, ar_p)[des.rows]
    Xab = np.hstack([Xa, des.X])

    M = {}
    M['beh'] = cv_ridge(des.X, y_sig, des.folds, A, IF, EMB)
    M['ar'] = cv_ridge(Xa, y_sig, des.folds, A, IF, EMB)
    M['ar_beh'] = cv_ridge(Xab, y_sig, des.folds, A, IF, EMB)
    M['beh_deriv'] = cv_ridge(des.X, y_der, des.folds, A, IF, EMB)
    M['ar_deriv'] = cv_ridge(ar_design(img.g_deriv, ar_p)[des.rows],
                             y_der, des.folds, A, IF, EMB)
    for k, r in M.items():
        print(f'  {k:10s} R2 = {r["r2_mean"][0]:+.4f} +/- {r["r2_sem"][0]:.4f} '
              f'(pooled {r["r2_pooled"][0]:+.4f})')

    dR2 = M['ar_beh']['r2_mean'][0] - M['ar']['r2_mean'][0]
    print(f'  UNIQUE behavior (AR+beh - AR): dR2 = {dR2:+.4f}')

    a_sig = float(np.median(M['beh']['alphas']))
    a_der = float(np.median(M['beh_deriv']['alphas']))
    null_sig = shift_null_r2(des.X, y_sig, des.folds, a_sig, des.dt, cfg,
                             cfg.n_shuffles_global, desc='null (signal)')
    null_der = shift_null_r2(des.X, y_der, des.folds, a_der, des.dt, cfg,
                             cfg.n_shuffles_global, desc='null (d/dt)')

    solo, loo = {}, {}
    for f, idx in des.groups.items():
        solo[f] = cv_ridge(des.X[:, idx], y_sig, des.folds, A, IF, EMB,
                           want_coefs=False)['r2_mean'][0]
        keep = [c for c in range(des.X.shape[1]) if c not in idx]
        loo[f] = M['beh']['r2_mean'][0] - cv_ridge(
            des.X[:, keep], y_sig, des.folds, A, IF, EMB,
            want_coefs=False)['r2_mean'][0]

    return dict(models=M, y_sig=y_sig, y_der=y_der, dR2_unique=dR2,
                null_sig=null_sig, null_der=null_der,
                p_sig=empirical_p(M['beh']['r2_mean'][0], null_sig),
                p_der=empirical_p(M['beh_deriv']['r2_mean'][0], null_der),
                solo=solo, loo=loo,
                kernels=kernels_from_result(M['beh'], des))


def kernels_from_result(res: dict, des: Design, out_col: int = 0) -> dict:
    """Per-fold coefficients -> time-domain kernels with SEM across folds."""
    out = {}
    for f, idx in des.groups.items():
        cf = res['coefs_folds'][:, idx, out_col]          # (n_fold, n_basis)
        K = cf @ des.basis.T                             # (n_fold, n_lag)
        out[f] = (K.mean(0), K.std(0, ddof=1) / np.sqrt(K.shape[0]), K)
    return out


@dataclass
class RoiEncoding:
    summary: pd.DataFrame                  # per-ROI R2 / dR2 / p / q
    kernels: np.ndarray                    # (n_roi, n_feat, n_lag) mean
    kernels_sem: np.ndarray
    solo: pd.DataFrame                     # (n_roi x n_feat) CV R2 alone
    loo: pd.DataFrame                      # (n_roi x n_feat) dR2 when removed
    preds: pd.DataFrame                    # held-out predictions per ROI
    roi_names: List[str]
    feat_names: List[str]
    lag_times: np.ndarray


def fit_roi_encoding(traces: pd.DataFrame, des: Design, cfg: Config,
                     per_feature: bool = True) -> RoiEncoding:
    """
    Per-ROI encoding models: which ROIs are behavior-coupled, and at what lag.

    For every ROI we fit behavior-only, AR-only and AR+behavior models, a
    circular-shift null, per-feature solo/LOO contributions and lag kernels.
    """
    rois = [c for c in traces.columns]
    feats = list(des.groups)
    A, IF, EMB = cfg.alphas, cfg.inner_folds, des.embargo
    ar_p = int(round(cfg.ar_order_s / des.dt))

    rows, preds = [], {}
    Kmean = np.full((len(rois), len(feats), des.lag_times.size), np.nan)
    Ksem = np.full_like(Kmean, np.nan)
    solo = pd.DataFrame(index=rois, columns=feats, dtype=float)
    loo = pd.DataFrame(index=rois, columns=feats, dtype=float)

    for i, roi in enumerate(tqdm(rois, desc='ROI encoding')):
        y_full = traces[roi].to_numpy(float)
        y = y_full[des.rows]
        Xa = ar_design(y_full, ar_p)[des.rows]
        ok = np.isfinite(y) & np.all(np.isfinite(Xa), 1)
        if ok.sum() < 100:
            continue
        yv = np.where(ok, y, np.nan)

        r_beh = cv_ridge(des.X, yv, des.folds, A, IF, EMB)
        r_ar = cv_ridge(Xa, yv, des.folds, A, IF, EMB, want_coefs=False)
        r_ab = cv_ridge(np.hstack([Xa, des.X]), yv, des.folds, A, IF, EMB,
                        want_coefs=False)
        a = float(np.median(r_beh['alphas']))
        null = shift_null_r2(des.X, yv, des.folds, a, des.dt, cfg,
                             cfg.n_shuffles_roi, desc=f'null {roi}')
        yd = savgol_safe(y_full, cfg.deriv_win_s, des.dt, deriv=1)[des.rows]
        r_der = cv_ridge(des.X, yd, des.folds, A, IF, EMB, want_coefs=False)

        kern = kernels_from_result(r_beh, des)
        for j, f in enumerate(feats):
            Kmean[i, j], Ksem[i, j] = kern[f][0], kern[f][1]
        pk = {f: des.lag_times[np.nanargmax(np.abs(Kmean[i, j]))]
              for j, f in enumerate(feats)}

        if per_feature:
            for f in feats:
                idx = des.groups[f]
                solo.loc[roi, f] = cv_ridge(des.X[:, idx], yv, des.folds, A, IF, EMB,
                                            want_coefs=False)['r2_mean'][0]
                keep = [c for c in range(des.X.shape[1]) if c not in idx]
                loo.loc[roi, f] = r_beh['r2_mean'][0] - cv_ridge(
                    des.X[:, keep], yv, des.folds, A, IF, EMB,
                    want_coefs=False)['r2_mean'][0]

        preds[roi] = r_beh['y_pred']
        rows.append(dict(
            roi=roi, r2_beh=r_beh['r2_mean'][0], sem_beh=r_beh['r2_sem'][0],
            r2_ar=r_ar['r2_mean'][0], r2_ar_beh=r_ab['r2_mean'][0],
            dR2_unique=r_ab['r2_mean'][0] - r_ar['r2_mean'][0],
            r2_deriv=r_der['r2_mean'][0],
            p_shift=empirical_p(r_beh['r2_mean'][0], null),
            z_shift=(r_beh['r2_mean'][0] - null.mean()) / (null.std() + 1e-12),
            best_feature=max(pk, key=lambda f: np.nanmax(
                np.abs(Kmean[i, feats.index(f)]))),
            peak_lag_velocity=pk.get('velocity', np.nan),
            peak_lag_pumping=pk.get('pumping', np.nan),
            peak_lag_reversal=pk.get('reversal', np.nan),
            alpha=a))

    summary = pd.DataFrame(rows).set_index('roi')
    summary['q_shift'] = bh_fdr(summary['p_shift'].to_numpy())
    summary['sig'] = summary['q_shift'] < 0.05
    return RoiEncoding(summary=summary, kernels=Kmean, kernels_sem=Ksem,
                       solo=solo, loo=loo, preds=pd.DataFrame(preds),
                       roi_names=rois, feat_names=feats, lag_times=des.lag_times)


def fit_pixel_encoding(img: Imaging, des: Design, cfg: Config,
                       feature_for_maps: str = 'velocity') -> dict:
    """Pixelwise encoding with per-pixel circular-shift null + BH-FDR."""
    Y = img.Ypix[des.rows]
    col_ok = np.isfinite(Y).all(0)
    Yfit = np.asarray(Y[:, col_ok], float)
    print(f'[pix] ridge on {Yfit.shape[1]} pixels ...')
    res = cv_ridge(des.X, Yfit, des.folds, cfg.alphas, cfg.inner_folds, des.embargo)
    a = float(np.median(res['alphas']))
    r2 = res['r2_mean']
    print(f'[pix] R2 median {np.nanmedian(r2):+.4f} | '
          f'95th {np.nanpercentile(r2, 95):+.4f} | max {np.nanmax(r2):+.4f}')

    null = shift_null_r2(des.X, Yfit, des.folds, a, des.dt, cfg,
                         cfg.n_shuffles_pixel, desc='pixel null')
    p = (1 + np.sum(null >= r2[None, :], 0)) / (1 + cfg.n_shuffles_pixel)
    q = bh_fdr(p)
    sig = q < 0.05
    print(f'[pix] significant at FDR<0.05: {sig.sum()}/{q.size} '
          f'({100 * sig.mean():.1f}%)')

    idx = des.groups[feature_for_maps]
    K = res['coefs'][idx, :].T @ des.basis.T            # (n_pix, n_lag)
    amp = K[np.arange(K.shape[0]), np.nanargmax(np.abs(K), 1)]
    peak_lag = des.lag_times[np.nanargmax(np.abs(K), 1)]
    return dict(res=res, r2=r2, p=p, q=q, sig=sig, null=null, K=K, amp=amp,
                peak_lag=peak_lag, col_ok=col_ok, Yfit=Yfit, alpha=a,
                feature=feature_for_maps)


def to_map(vec, pix_mask, col_ok) -> np.ndarray:
    """Scatter a per-valid-pixel vector back into an (H,W) image."""
    full = np.full(int(pix_mask.sum()), np.nan)
    full[col_ok] = vec
    img = np.full(pix_mask.shape, np.nan)
    img[pix_mask] = full
    return img


# ===========================================================================
# 11. DECODING (5-HT -> behavior)
# ===========================================================================
def decode_cv(Y, target, des: Design, cfg: Config, n_pcs: Optional[int] = None,
              alphas=None):
    """
    Decode a behavior variable from the 5-HT field. PCA (when ``n_pcs`` is set)
    is fit INSIDE each training fold, so there is no leakage.
    """
    Y = np.asarray(Y, float)
    target = np.asarray(target, float)
    alphas = cfg.alphas if alphas is None else np.atleast_1d(alphas)
    sig_lags = -des.lag_samples[::-1]                 # signal leads behavior
    Bdec, _ = raised_cosine_basis(sig_lags, cfg.n_lag_basis)

    n = Y.shape[0]
    pred = np.full(n, np.nan)
    r2f, wmaps = [], []
    for tr, te in des.folds:
        tr_i = tr[np.isfinite(target[tr])]
        if tr_i.size < 60:
            continue
        mu, sd = Y[tr_i].mean(0), Y[tr_i].std(0) + 1e-12
        Ztr, Zte = (Y[tr_i] - mu) / sd, (Y[te] - mu) / sd
        if n_pcs:
            k = int(min(n_pcs, min(Ztr.shape) - 1))
            _, _, Vt = np.linalg.svd(Ztr, full_matrices=False)
            Vk = Vt[:k].T
            Ptr, Pte = Ztr @ Vk, Zte @ Vk
        else:
            k, Vk = Ztr.shape[1], np.eye(Ztr.shape[1])
            Ptr, Pte = Ztr, Zte
        Dtr = np.concatenate([project_lags(Ptr[:, j], Bdec, sig_lags)
                              for j in range(k)], 1)
        Dte = np.concatenate([project_lags(Pte[:, j], Bdec, sig_lags)
                              for j in range(k)], 1)
        ok_tr, ok_te = np.all(np.isfinite(Dtr), 1), np.all(np.isfinite(Dte), 1)
        if ok_tr.sum() < 40 or ok_te.sum() < 10:
            continue
        dmu, dsd = Dtr[ok_tr].mean(0), Dtr[ok_tr].std(0) + 1e-12
        ymu = target[tr_i][ok_tr].mean()
        Xi = (Dtr[ok_tr] - dmu) / dsd
        yi = target[tr_i][ok_tr] - ymu

        if alphas.size > 1:
            sc = np.zeros(alphas.size)
            for itr, ite in blocked_folds(int(ok_tr.sum()), cfg.inner_folds,
                                          des.embargo):
                Bp = _ridge_paths(Xi[itr], yi[itr][:, None], alphas)
                for ai in range(alphas.size):
                    sc[ai] += r2_score(yi[ite], (Xi[ite] @ Bp[ai]).ravel())
            a = float(alphas[int(np.argmax(sc))])
        else:
            a = float(alphas[0])
        coef = _ridge_paths(Xi, yi[:, None], [a])[0][:, 0]
        pr = ((Dte[ok_te] - dmu) / dsd) @ coef + ymu
        pred[te[ok_te]] = pr
        r2f.append(r2_score(target[te[ok_te]], pr))
        wmaps.append(Vk @ np.sum(coef.reshape(k, cfg.n_lag_basis) @ Bdec.T, 1))

    r2f = np.array(r2f, float)
    with _quiet():
        return dict(pred=pred, r2=np.nanmean(r2f), r2_folds=r2f,
                    sem=np.nanstd(r2f, ddof=1) / max(1, np.sqrt(r2f.size)),
                    wmap=np.nanmean(wmaps, 0) if wmaps else None)


def run_decoding(Y, features: Dict[str, np.ndarray], des: Design, cfg: Config,
                 n_pcs: Optional[int], null_for: str = 'velocity',
                 n_shuffles: Optional[int] = None) -> dict:
    """Decode each requested behavior variable + a shift null for one of them."""
    out = {}
    for name in cfg.decode_targets:
        if name not in features:
            continue
        out[name] = decode_cv(Y, features[name][des.rows], des, cfg, n_pcs)
        print(f'  decode {name:11s} CV R2 = {out[name]["r2"]:+.4f} '
              f'+/- {out[name]["sem"]:.4f}')
    if null_for in out:
        lo, hi = _shift_range(Y.shape[0], des.dt, cfg)
        rng = np.random.default_rng(cfg.seed + 2)
        n_sh = n_shuffles or cfg.n_shuffles_decoder
        nulls = [np.nanmean(decode_cv(circshift_rows(Y, int(k)),
                                      features[null_for][des.rows], des, cfg,
                                      n_pcs, alphas=[1e2])['r2_folds'])
                 for k in tqdm(rng.integers(lo, hi, n_sh), desc='decoder null')]
        out[null_for]['null'] = np.array(nulls)
        out[null_for]['p_shift'] = empirical_p(out[null_for]['r2'], np.array(nulls))
        print(f'  {null_for} decoder p_shift = {out[null_for]["p_shift"]:.4g}')
    return out


# ===========================================================================
# 12. LAGGED CORRELATION, TIME-RESOLVED COUPLING, EVENT-TRIGGERED AVERAGES
# ===========================================================================
def lagged_corr_matrix(Y, F, lag_samples, n_shuffles: int = 0, dt: float = 1.0,
                       min_shift_s: float = 45.0, seed: int = 0):
    """
    Full (n_channel x n_feature x n_lag) lagged correlation via matmuls.

    ``r[k, m, l] = corr(Y[t, k], F[t - lag_samples[l], m])`` so a POSITIVE lag
    means the behavior feature leads the signal. Shift nulls (on Y) give a
    p-value for max|r| across lags, corrected across channels x features.
    """
    Y = np.asarray(Y, float)
    F = np.asarray(F, float)
    lags = np.asarray(lag_samples, int)
    T = Y.shape[0]
    lo, hi = max(0, lags.max()), T + min(0, lags.min())
    blk = np.arange(lo, hi)
    keep = np.all(np.isfinite(Y[blk]), 1)
    for L in lags:
        keep &= np.all(np.isfinite(F[blk - L]), 1)
    blk = blk[keep]
    n = blk.size
    Ys = nanzscore(Y[blk])
    Fs = [nanzscore(F[blk - L]) for L in lags]

    r = np.stack([(Ys.T @ f) / n for f in Fs], -1)        # (K,M,n_lag)
    best = np.nanargmax(np.abs(r), -1)
    r_best = np.take_along_axis(r, best[..., None], -1)[..., 0]
    lag_best = lags[best]

    p = q = None
    if n_shuffles:
        rng = np.random.default_rng(seed)
        lo_s = int(round(min_shift_s / dt))
        ks = rng.integers(lo_s, max(lo_s + 1, n - lo_s), n_shuffles)
        null = np.empty((n_shuffles,) + r_best.shape)
        for i, k in enumerate(ks):
            Yr = np.roll(Ys, int(k), axis=0)
            rr = np.stack([(Yr.T @ f) / n for f in Fs], -1)
            null[i] = np.nanmax(np.abs(rr), -1)
        p = (1 + (null >= np.abs(r_best)[None]).sum(0)) / (1 + n_shuffles)
        q = bh_fdr(p.ravel()).reshape(p.shape)
    return dict(r=r, r_best=r_best, lag_best=lag_best, lags=lags,
                lag_times=lags * dt, p=p, q=q, n=n)


def windowed_corr(Y, x, dt: float, win_s: float, step_s: float, lag: int = 0):
    """Sliding-window correlation of every column of Y with x (at fixed lag)."""
    Y = np.asarray(Y, float)
    x = np.asarray(lag_matrix(x, [lag])[:, 0], float)
    w, s = max(8, int(round(win_s / dt))), max(1, int(round(step_s / dt)))
    starts = np.arange(0, max(1, Y.shape[0] - w + 1), s)
    out = np.full((Y.shape[1], starts.size), np.nan)
    for j, t0 in enumerate(starts):
        sl = slice(t0, t0 + w)
        xa = x[sl]
        for k in range(Y.shape[1]):
            ya = Y[sl, k]
            m = np.isfinite(xa) & np.isfinite(ya)
            if m.sum() > max(8, w // 4) and np.nanstd(xa[m]) > 0 and np.nanstd(ya[m]) > 0:
                out[k, j] = stats.pearsonr(xa[m], ya[m])[0]
    return out, (starts + w / 2) * dt


def windowed_prediction_quality(y, yhat, dt, win_s, step_s, metric='r'):
    """
    'When does the model work?' — local agreement between the measured signal
    and the *globally* cross-validated prediction (no refitting, no leakage).
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    w, s = max(8, int(round(win_s / dt))), max(1, int(round(step_s / dt)))
    starts = np.arange(0, max(1, y.size - w + 1), s)
    out = np.full(starts.size, np.nan)
    for j, t0 in enumerate(starts):
        sl = slice(t0, t0 + w)
        m = np.isfinite(y[sl]) & np.isfinite(yhat[sl])
        if m.sum() < max(8, w // 4):
            continue
        out[j] = (stats.pearsonr(y[sl][m], yhat[sl][m])[0] if metric == 'r'
                  else r2_score(y[sl][m], yhat[sl][m]))
    return out, (starts + w / 2) * dt


def event_triggered(Y, onsets, win: int, normalize: str = 'base'):
    """(n_event, 2*win+1, K) snippets. normalize: 'none'|'base'|'z'."""
    Y = np.atleast_2d(np.asarray(Y, float).T).T
    out = []
    for o in np.asarray(onsets, int):
        if o - win < 0 or o + win >= Y.shape[0]:
            continue
        s = Y[o - win:o + win + 1].copy()
        if not np.isfinite(s).all():
            continue
        if normalize == 'z':
            sd = np.nanstd(s, 0)
            s = (s - np.nanmean(s, 0)) / np.where(sd > 0, sd, np.nan)
        elif normalize == 'base':
            s = s - np.nanmean(s[:win // 2], 0)
        out.append(s)
    return np.array(out)


def eta_mean_sem(E):
    if E.size == 0:
        return None, None
    return E.mean(0), E.std(0, ddof=1) / np.sqrt(E.shape[0])


def pre_post_encounter_coupling(traces: pd.DataFrame, features: Dict[str, np.ndarray],
                                img: Imaging, cfg: Config,
                                feature_list=('velocity', 'pumping', 'mean_curv')):
    """Lagged max|r| per ROI computed separately before and after the encounter."""
    lag = np.arange(int(round(cfg.lag_min_s / img.dt)),
                    int(round(cfg.lag_max_s / img.dt)) + 1)
    F = np.column_stack([features[f] for f in feature_list])
    rows = []
    for epoch, sl in (('pre', slice(0, img.enc_idx)),
                      ('post', slice(img.enc_idx, img.T))):
        Y = traces.to_numpy()[sl]
        if Y.shape[0] < 4 * lag.size:
            continue
        res = lagged_corr_matrix(Y, F[sl], lag, dt=img.dt)
        for i, roi in enumerate(traces.columns):
            for j, f in enumerate(feature_list):
                rows.append(dict(epoch=epoch, roi=roi, feature=f,
                                 r=res['r_best'][i, j],
                                 lag_s=res['lag_best'][i, j] * img.dt))
    return pd.DataFrame(rows)


def mannwhitney_state(trace, state_bool):
    """ΔR/R in forward vs reversal frames."""
    x = np.asarray(trace, float)
    s = np.asarray(state_bool, bool)
    f, r = x[~s & np.isfinite(x)], x[s & np.isfinite(x)]
    if f.size < 5 or r.size < 5:
        return dict(u=np.nan, p=np.nan, rbc=np.nan, n_fwd=f.size, n_rev=r.size)
    u, p = stats.mannwhitneyu(f, r, alternative='two-sided')
    return dict(u=u, p=p, rbc=1 - 2 * u / (f.size * r.size),
                n_fwd=f.size, n_rev=r.size)


def scatter_corr(x, y, xlabel, ylabel, ax=None, color_by_time=True, cmap='viridis'):
    """Scatter + Pearson/Spearman, NaN-safe."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    rp, pp = stats.pearsonr(x[m], y[m])
    rs, ps = stats.spearmanr(x[m], y[m])
    ax = ax or plt.subplots()[1]
    if color_by_time:
        sc = ax.scatter(x[m], y[m], c=np.arange(x.size)[m], cmap=cmap, s=10, alpha=.6)
        plt.colorbar(sc, ax=ax, shrink=.6, pad=.02, label='frame')
    else:
        ax.scatter(x[m], y[m], s=8, alpha=.4, color='steelblue')
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(f'pearson r={rp:.2f} (p={pp:.1e})\nspearman r={rs:.2f} (p={ps:.1e})',
                 fontsize=9)
    return dict(pearson_r=rp, pearson_p=pp, spearman_r=rs, spearman_p=ps)


def binned_relationship(x, y, n_bins=20, xlabel='x', ylabel='y', ax=None,
                        color='darkorange'):
    """Quantile-bin x; plot mean +/- SEM of y; correlate the bin means."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    edges = np.nanquantile(x, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    b = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
    xm, ym, ys = [], [], []
    for k in range(n_bins):
        s = b == k
        if s.sum() == 0:
            continue
        xm.append(x[s].mean())
        ym.append(y[s].mean())
        ys.append(y[s].std(ddof=1) / np.sqrt(s.sum()))
    xm, ym, ys = map(np.asarray, (xm, ym, ys))
    r, p = stats.pearsonr(xm, ym)
    ax = ax or plt.subplots()[1]
    ax.errorbar(xm, ym, yerr=ys, fmt='o-', color=color, capsize=3)
    ax.set(xlabel=xlabel, ylabel=f'{ylabel} (bin mean +/- SEM)')
    ax.set_title(f'binned r={r:.2f} (p={p:.1e}), n_bins={n_bins}', fontsize=9)
    return dict(x=xm, y=ym, sem=ys, r=r, p=p)


# ===========================================================================
# 13. PLOTTING
# ===========================================================================
def _shade_state(ax, t, state, color='gray', alpha=0.25):
    ax.fill_between(t, 0, 1, where=np.asarray(state, bool),
                    transform=ax.get_xaxis_transform(), color=color,
                    alpha=alpha, lw=0)


def _imshow_ref(ax, ref):
    ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5),
              vmax=np.nanpercentile(ref, 99))
    ax.axis('off')


def _heatmap(ax, M, xticklabels=None, yticklabels=None, cmap='RdBu_r',
             vlim=None, title='', cbar_label='', annot=False, fmt='{:.2f}'):
    M = np.asarray(M, float)
    v = vlim if vlim is not None else np.nanmax(np.abs(M)) or 1e-6
    im = ax.imshow(M, cmap=cmap, vmin=-v if cmap == 'RdBu_r' else np.nanmin(M),
                   vmax=v, aspect='auto')
    if xticklabels is not None:
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels, rotation=90, fontsize=7)
    if yticklabels is not None:
        ax.set_yticks(range(len(yticklabels)))
        ax.set_yticklabels(yticklabels, fontsize=7)
    if annot:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, fmt.format(M[i, j]), ha='center', va='center',
                            fontsize=6)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.035, label=cbar_label)
    return im


# ---- 13.1 ROI mapping validation -----------------------------------------
def plot_roi_mapping_validation(rs: RoiSet, fixed_ref, img: Imaging, cfg: Config):
    """
    Six-panel proof that full-res ROIs were mapped into the binned grid correctly:
    (a) drawn ROIs on the full-res reference, (b) binned ROIs on the binned
    anatomy, (c) fractional occupancy, (d) recall/IoU per ROI, (e) centroid
    shift + voxel-count ratio, (f) occupancy histogram (boundary voxels).
    """
    labels = rs.labels
    idx_of = {n: i for i, n in enumerate(rs.labels)}
    colors = [roi_color(n, i) for i, n in enumerate(labels)]
    cmap = ListedColormap(colors)
    cmap.set_bad('none')
    norm = BoundaryNorm(np.arange(0.5, len(colors) + 1.5), cmap.N)

    fig = plt.figure(figsize=(17, 9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.25)

    ax = fig.add_subplot(gs[0, 0])
    _imshow_ref(ax, np.nanmax(fixed_ref, 0))
    ax.imshow(np.ma.masked_equal(np.nanmax(rs.roi_full, 0), 0), cmap=cmap,
              norm=norm, alpha=0.5)
    ax.set_title(f'drawn ROIs, FULL res\n{rs.roi_full.shape}', fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    _imshow_ref(ax, img.ref)
    ax.imshow(np.ma.masked_equal(np.nanmax(rs.roi_binned, 0), 0), cmap=cmap,
              norm=norm, alpha=0.5)
    for i, n in enumerate(labels):
        ax.contour(rs.masks2d[n].astype(float), levels=[0.5],
                   colors=[colors[i]], linewidths=1.2)
    ax.set_title(f'binned ROIs on imaging grid\n{rs.roi_binned.shape} '
                 f'(bin={rs.bin_factors})', fontsize=10)

    ax = fig.add_subplot(gs[0, 2])
    occ2d = np.nanmax(rs.occupancy.max(1), 0)
    im = ax.imshow(np.where(occ2d > 0, occ2d, np.nan), cmap=_cmap('viridis'),
                   vmin=0, vmax=1)
    ax.axis('off')
    ax.set_title('max fractional occupancy\n(1 = block fully inside an ROI)',
                 fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046)

    v = rs.validation.reindex(labels)
    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(labels))
    ax.bar(xs - 0.2, v['recall'], 0.4, color=colors, label='recall')
    ax.bar(xs + 0.2, v['iou'], 0.4, color=colors, alpha=0.5, hatch='//', label='IoU')
    ax.axhline(1, color='k', lw=0.6, ls=':')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('overlap after upsampling')
    ax.legend(fontsize=7)
    ax.set_title('round-trip fidelity (recall should be ~1)', fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    ax.bar(xs, v['centroid_shift_um'], color=colors)
    lim = np.linalg.norm(np.array(cfg.voxel_um) * np.array(rs.bin_factors)) / 2
    ax.axhline(lim, color='crimson', ls='--',
               label=f'half binned-voxel diagonal ({lim:.1f} um)')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=7)
    ax.set_ylabel('centroid shift (um)')
    ax.legend(fontsize=7)
    ax.set_title('geometric bias (must sit below the line)', fontsize=10)

    ax = fig.add_subplot(gs[1, 2])
    for i, n in enumerate(labels):
        o = rs.occupancy[idx_of[n]]
        o = o[o > 0]
        ax.hist(o, bins=np.linspace(0, 1, 21), histtype='step', lw=1.6,
                color=colors[i], label=f'{n} ({v.loc[n, "n_px_2d"]} px)')
    ax.axvline(cfg.roi_min_occupancy, color='k', ls='--',
               label=f'threshold={cfg.roi_min_occupancy}')
    ax.set(xlabel='fractional occupancy', ylabel='binned voxels')
    ax.legend(fontsize=6)
    ax.set_title('boundary voxels resolved by the threshold', fontsize=10)

    fig.suptitle('ROI mapping validation: full-res labels -> binned imaging grid',
                 fontweight='bold')
    return savefig(fig, 'roi_mapping_validation', cfg)

def plot_roi_vox_trace_heatmap(traces: Dict[str, pd.DataFrame], img: Imaging,
                              comparison: Optional[pd.DataFrame], cfg: Config,
                              reference: Optional[pd.DataFrame] = None):
    vox, mipt = traces['vox'], traces['mip']
    rois = list(vox.columns)
    fig, axes = plt.subplots(2,1, figsize=(12,11))

    vox = vox.to_numpy()
    Z = nanzscore(vox)
    ax = axes[0]
    vmin = np.nanpercentile(vox,1)
    vmax = np.nanpercentile(vox,99)
    im = ax.imshow(vox.T, aspect='auto', cmap='plasma', vmin=vmin, vmax=vmax,
                   extent=[img.t[0], img.t[-1], len(rois), 0])
    ax.set_yticks(np.arange(len(rois)) + 0.5)
    ax.set_yticklabels(rois, fontsize=7)
    ax.axvline(img.t[img.enc_idx], color='k', ls='--')
    ax.set_title('ROI traces', fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.04)        
    ax = axes[1]
    vmin = np.nanpercentile(Z,1)
    vmax = np.nanpercentile(Z,99)
    vv = np.max((np.abs(vmin), np.abs(vmax)))
    im = ax.imshow(Z.T, aspect='auto', cmap='RdBu_r', vmin=-vv, vmax=vv,
                   extent=[img.t[0], img.t[-1], len(rois), 0])
    ax.set_yticks(np.arange(len(rois)) + 0.5)
    ax.set_yticklabels(rois, fontsize=7)
    ax.axvline(img.t[img.enc_idx], color='k', ls='--')
    ax.set_title('ROI traces (zscore)', fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.04)
    return savefig(fig, 'roi_vox_heatmap', cfg)                 

def plot_roi_trace_validation(traces: Dict[str, pd.DataFrame], img: Imaging,
                              comparison: Optional[pd.DataFrame], cfg: Config,
                              reference: Optional[pd.DataFrame] = None):
    """Extracted per-ROI traces vs bulk MIP and vs ``quantified_roi.csv``."""
    vox, mipt = traces['vox'], traces['mip']
    rois = list(vox.columns)
    fig = plt.figure(figsize=(15, 4 + 1.1 * len(rois)))
    gs = GridSpec(len(rois) + 2, 3, figure=fig, hspace=0.55, wspace=0.28)

    for i, roi in enumerate(rois):
        ax = fig.add_subplot(gs[i, :2])
        c = roi_color(roi, i)
        ax.plot(img.t, vox[roi], color=c, lw=1.3, label=f'{roi} (3-D voxels)')
        if roi in mipt:
            ax.plot(img.t, mipt[roi], color='k', lw=0.7, alpha=0.6, label='z-MIP mask')
        if reference is not None:
            ref = reference.rename(columns={c_: canonical_roi_name(c_)
                                            for c_ in reference.columns})
            if roi in ref:
                n = min(len(ref), img.T)
                ax.plot(img.t[:n], ref[roi].to_numpy()[:n], color='crimson',
                        lw=0.7, ls='--', label='quantified_roi.csv')
        ax.axvline(img.t[img.enc_idx], color='k', ls='--', lw=0.8)
        ax.set_ylabel('dR/R', fontsize=8)
        ax.legend(fontsize=6, ncol=3, loc='upper right')
        if i < len(rois) - 1:
            ax.set_xticklabels([])
    ax.set_xlabel('time (s)')

    ax = fig.add_subplot(gs[:len(rois) // 2 or 1, 2])
    Z = nanzscore(vox.to_numpy())
    im = ax.imshow(Z.T, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3,
                   extent=[img.t[0], img.t[-1], len(rois), 0])
    ax.set_yticks(np.arange(len(rois)) + 0.5)
    ax.set_yticklabels(rois, fontsize=7)
    ax.axvline(img.t[img.enc_idx], color='k', ls='--')
    ax.set_title('ROI traces (z)', fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.04)

    ax = fig.add_subplot(gs[len(rois) // 2 or 1:len(rois), 2])
    C = np.corrcoef(np.nan_to_num(nanzscore(vox.to_numpy())).T)
    _heatmap(ax, C, rois, rois, vlim=1, title='ROI-ROI correlation',
             cbar_label='r', annot=len(rois) <= 8)

    ax = fig.add_subplot(gs[len(rois):, :])
    if comparison is not None:
        xs = np.arange(len(comparison))
        ax.bar(xs, comparison['r'], color=[roi_color(n, i)
                                           for i, n in enumerate(comparison.index)])
        ax.axhline(0.99, color='crimson', ls='--', label='r = 0.99')
        ax.set_xticks(xs)
        ax.set_xticklabels(comparison.index, rotation=25, ha='right', fontsize=7)
        ax.set_ylim(min(0.8, np.nanmin(comparison['r']) - 0.02), 1.005)
        ax.set_ylabel('r vs quantified_roi.csv')
        ax.legend(fontsize=7)
        ax.set_title('independent check: extraction reproduces the stored traces',
                     fontsize=10)
    else:
        ax.text(0.5, 0.5, 'quantified_roi.csv not found — skipping cross-check',
                ha='center', transform=ax.transAxes)
        ax.axis('off')

    fig.suptitle('ROI trace extraction validation', fontweight='bold')
    return savefig(fig, 'roi_trace_validation', cfg)


# ---- 13.2 overview -------------------------------------------------------
def plot_behavior_overview(beh_df: pd.DataFrame, traces: pd.DataFrame,
                           bulk, img: Imaging, cfg: Config):
    """Behavior stack + bulk 5-HT + per-ROI 5-HT, aligned to the encounter."""
    x = beh_df['time'].to_numpy() - img.t[img.enc_idx]
    rev = beh_df['rev_state'].to_numpy() > 0
    panels = [('speed', 'Speed\n(mm/s)'), ('vel', 'Vel.\n(mm/s)'),
              ('mean_abs_curv', 'Mean |ang|\n(rad)'),
              ('head_angle', 'Head ang\n(rad)'), ('pump_rate', 'pumps/s')]
    fig, axes = plt.subplots(len(panels) + 2, 1, figsize=(13, 11), sharex=True,
                             gridspec_kw={'height_ratios': [1] * len(panels) + [2, 2.4]})
    for ax, (k, lab) in zip(axes, panels):
        ax.plot(x, beh_df[k], c='k', lw=1)
        ax.set_ylabel(lab, fontsize=8)
    axes[len(panels)].plot(x, bulk, c=C_SIGNAL, lw=2)
    axes[len(panels)].set_ylabel('bulk dR/R', fontsize=8)
    for i, roi in enumerate(traces.columns):
        axes[-1].plot(x, traces[roi], color=roi_color(roi, i), lw=1.2, label=roi)
    axes[-1].set_ylabel('per-ROI dR/R', fontsize=8)
    axes[-1].legend(fontsize=6, ncol=4)
    for ax in axes:
        ax.axvline(0, c='k', ls='--')
        _shade_state(ax, x, rev)
        ax.set_xlim(x[0], x[-1])
    axes[-1].set_xlabel('time from encounter (s)')
    fig.suptitle('Behavior and extracellular 5-HT by ROI', fontweight='bold')
    plt.tight_layout()
    return savefig(fig, 'behavior_overview', cfg)


def plot_mask_provenance(img: Imaging, cfg: Config):
    """Where pixels are lost, stage by stage (mask must not be eroded)."""
    H, W = img.pix_mask.shape
    stages = [('FOV', np.ones((H, W), bool)), ('data support', img.data_support)]
    if img.vm_majority is not None:
        stages += [('valid_mask majority-z (old)', img.vm_majority),
                   ('valid_mask ANY-z (fixed)', img.vm_any)]
    stages += [('support (tidied)', img.support), ('FINAL pix_mask', img.pix_mask)]

    fig = plt.figure(figsize=(16, 7.5))
    gs = GridSpec(2, len(stages), figure=fig, height_ratios=[1, 0.9],
                  hspace=0.35, wspace=0.15)
    for i, (nm, m) in enumerate(stages):
        ax = fig.add_subplot(gs[0, i])
        _imshow_ref(ax, img.ref)
        ax.imshow(np.ma.masked_where(~m, np.ones_like(img.ref)), cmap='autumn',
                  alpha=0.45, vmin=0, vmax=1)
        ax.contour(m.astype(float), levels=[0.5], colors=[C_SIGNAL], linewidths=1.1)
        ax.set_title(f'{nm}\n{m.sum()} px ({100 * m.sum() / (H * W):.1f}%)', fontsize=8)

    ax = fig.add_subplot(gs[1, :2])
    cnt = [m.sum() for _, m in stages]
    ax.bar(range(len(cnt)), cnt, color=['0.7', '#2C7FB8', 'crimson', C_SIGNAL,
                                       '#E2711D', 'purple'][:len(cnt)])
    for i, c in enumerate(cnt):
        ax.text(i, c, f'{c}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([s[0] for s in stages], rotation=25, ha='right', fontsize=7)
    ax.set_ylabel('pixels retained')

    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(np.where(img.support, img.finite_frac_raw, np.nan),
                   cmap=_cmap('viridis'), vmin=0, vmax=1)
    ax.axis('off')
    ax.set_title('finite-frame fraction (raw)', fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[1, 3])
    im = ax.imshow(img.pix_std, cmap='magma')
    ax.axis('off')
    ax.set_title('per-pixel SD of dR/R', fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[1, 4:])
    lost = img.support & ~img.pix_mask
    _imshow_ref(ax, img.ref)
    ax.imshow(np.ma.masked_where(~lost, np.ones_like(img.ref)), cmap='cool', alpha=.9)
    ax.set_title(f'dropped after gap-fill: {lost.sum()}\n'
                 '(scattered = fine, rim = erosion)', fontsize=8)
    fig.suptitle('Mask provenance', fontweight='bold')
    return savefig(fig, 'mask_provenance', cfg)


def plot_design_diagnostics(des: Design, features, img: Imaging, cfg: Config):
    fig = plt.figure(figsize=(15, 8))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1.6, 1], hspace=.4, wspace=.3)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(des.lag_times, des.basis, lw=1.5)
    ax.axvline(0, color='k', ls='--', lw=.8)
    ax.set(xlabel='lag (s)  [+ = behavior leads]', ylabel='weight')
    ax.set_title(f'raised-cosine lag basis (n={cfg.n_lag_basis})', fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    Xz = nanzscore(des.X)
    ax.imshow(Xz.T, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3,
              extent=[des.t_rel[0], des.t_rel[-1], des.X.shape[1], 0])
    for f, idx in des.groups.items():
        ax.axhline(idx[0], color='k', lw=.4)
        ax.text(des.t_rel[0], np.mean(idx), f, ha='right', va='center', fontsize=6)
    ax.set_yticks([])
    ax.set_xlabel('time from encounter (s)')
    ax.set_title('design matrix (z-scored)', fontsize=10)

    ax = fig.add_subplot(gs[0, 2])
    keys = list(features)
    F = nanzscore(np.column_stack([features[k][des.rows] for k in keys]))
    _heatmap(ax, np.corrcoef(np.nan_to_num(F).T), keys, keys, vlim=1,
             title='feature collinearity (why ridge)', cbar_label='r')

    ax = fig.add_subplot(gs[1, :2])
    for k in ('velocity', 'speed', 'head_angle', 'mean_curv', 'pumping'):
        if k in features:
            ax.plot(des.t_rel, nanzscore(features[k][des.rows]), lw=.9, alpha=.8, label=k)
    ax.plot(des.t_rel, nanzscore(img.g_det[des.rows]), color='k', lw=1.8,
            label='5-HT (detrended)')
    _shade_state(ax, des.t_rel, features['reversal'][des.rows] > 0)
    ax.axvline(0, color='k', ls='--')
    ax.legend(fontsize=7, ncol=6)
    ax.set(xlabel='time from encounter (s)', ylabel='z')

    ax = fig.add_subplot(gs[1, 2])
    for i, (tr, te) in enumerate(des.folds):
        ax.plot(tr, np.full(tr.size, i), '|', color='0.75', ms=4)
        ax.plot(te, np.full(te.size, i), '|', color='crimson', ms=4)
    ax.set(xlabel='sample', ylabel='fold')
    ax.set_title(f'blocked CV, {cfg.embargo_s:.0f}s embargo', fontsize=10)
    fig.suptitle('Design matrix and cross-validation scheme', fontweight='bold')
    return savefig(fig, 'design_diagnostics', cfg)


def plot_global_encoding(glob_res: dict, des: Design, features, cfg: Config):
    M = glob_res['models']
    y = glob_res['y_sig']
    res_b, res_ab, res_ar = M['beh'], M['ar_beh'], M['ar']
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[1.2, 1.2, 1, 1],
                  hspace=.55, wspace=.32)

    ax = fig.add_subplot(gs[0, :])
    ax.plot(des.t_rel, y, color='k', lw=1.3, label='measured (detrended)')
    ax.plot(des.t_rel, res_b['y_pred'], color=C_BEH, lw=1.3,
            label=f'behavior, held-out (R2={res_b["r2_mean"][0]:.3f})')
    _shade_state(ax, des.t_rel, features['reversal'][des.rows] > 0, alpha=.2)
    ax.axvline(0, color='k', ls='--')
    ax.legend(fontsize=9, ncol=2)
    ax.set_ylabel('dR/R')
    ax.set_title('Cross-validated prediction from behavior alone', fontsize=10)

    ax = fig.add_subplot(gs[1, :])
    ax.plot(des.t_rel, y, color='k', lw=1.3, label='measured')
    ax.plot(des.t_rel, res_ab['y_pred'], color=C_ARBEH, lw=1.2,
            label=f'AR+behavior (R2={res_ab["r2_mean"][0]:.3f})')
    ax.plot(des.t_rel, res_ar['y_pred'], color=C_AR, lw=1.0, alpha=.8,
            label=f'AR only (R2={res_ar["r2_mean"][0]:.3f})')
    ax.axvline(0, color='k', ls='--')
    ax.legend(fontsize=9, ncol=3)
    ax.set(xlabel='time from encounter (s)', ylabel='dR/R')
    ax.set_title('Does behavior add anything beyond the signal\'s own past?',
                 fontsize=10)

    ax = fig.add_subplot(gs[2, 0])
    ok = np.isfinite(res_b['y_pred'])
    ax.scatter(res_b['y_pred'][ok], y[ok], s=6, alpha=.3, c=des.t_rel[ok],
               cmap='viridis')
    lim = [min(np.nanmin(res_b['y_pred']), y.min()),
           max(np.nanmax(res_b['y_pred']), y.max())]
    ax.plot(lim, lim, 'k--', lw=1)
    ax.set(xlabel='predicted', ylabel='measured')
    ax.set_title(f'held-out r={stats.pearsonr(res_b["y_pred"][ok], y[ok])[0]:.2f}',
                 fontsize=10)

    ax = fig.add_subplot(gs[2, 1])
    xs = np.arange(len(res_b['r2_folds']))
    ax.bar(xs - .18, res_b['r2_folds'][:, 0], .36, color=C_BEH, label='behavior')
    ax.bar(xs + .18, res_ab['r2_folds'][:, 0] - res_ar['r2_folds'][:, 0], .36,
           color=C_ARBEH, label='unique (vs AR)')
    ax.axhline(0, color='k', lw=.8)
    ax.legend(fontsize=8)
    ax.set(xlabel='fold', ylabel='R2')
    ax.set_title('per-fold stability', fontsize=10)

    ax = fig.add_subplot(gs[2, 2])
    nl = int(60 / des.dt)
    ax.plot(np.arange(nl) * des.dt, acf(y, nl), color='k', label='signal')
    ax.plot(np.arange(nl) * des.dt, acf(y - res_b['y_pred'], nl), color=C_BEH,
            label='residual')
    ax.axhline(0, color='k', lw=.6)
    ax.legend(fontsize=8)
    ax.set(xlabel='lag (s)', ylabel='ACF')
    ax.set_title('residual structure', fontsize=10)

    ax = fig.add_subplot(gs[3, 0])
    for nl_, ob, lab, c in ((glob_res['null_sig'], res_b['r2_mean'][0], 'signal', C_SIGNAL),
                            (glob_res['null_der'], M['beh_deriv']['r2_mean'][0],
                             'd/dt signal', C_DERIV)):
        ax.hist(nl_, bins=30, alpha=.5, color=c, label=f'{lab} null')
        ax.axvline(ob, color=c, lw=2.5)
    ax.legend(fontsize=7)
    ax.set(xlabel='CV R2 (circular-shift null)', ylabel='count')
    ax.set_title(f'shift test p={glob_res["p_sig"]:.3g} / {glob_res["p_der"]:.3g}',
                 fontsize=10)

    for col, (d, lab, c) in enumerate(((glob_res['solo'], 'CV R2 (feature alone)', C_SIGNAL),
                                       (glob_res['loo'], 'dR2 when removed', C_BEH))):
        ax = fig.add_subplot(gs[3, 1 + col])
        ks = sorted(d, key=d.get)
        ax.barh(range(len(ks)), [d[k] for k in ks], color=c)
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels(ks, fontsize=7)
        ax.axvline(0, color='k', lw=.8)
        ax.set_xlabel(lab)
    fig.suptitle('Global encoding model: prediction and validation', fontweight='bold')
    return savefig(fig, 'global_encoding', cfg)


def plot_global_kernels(kern: dict, des: Design, cfg: Config, ncol: int = 4):
    nrow = int(np.ceil(len(kern) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.8 * ncol, 2.7 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for i, (f, (m, s, _)) in enumerate(kern.items()):
        ax = axes[i]
        ax.plot(des.lag_times, m, color=C_ARBEH, lw=2)
        ax.fill_between(des.lag_times, m - 2 * s, m + 2 * s, color=C_ARBEH, alpha=.25)
        ax.axhline(0, color='k', lw=.7)
        ax.axvline(0, color='k', ls='--', lw=.8)
        pk = des.lag_times[np.nanargmax(np.abs(m))]
        ax.axvline(pk, color='crimson', ls=':', lw=1.2)
        ax.set_title(f'{f} (peak {pk:+.1f}s)', fontsize=9)
        if i % ncol == 0:
            ax.set_ylabel('weight')
    for j in range(len(kern), axes.size):
        axes[j].axis('off')
    for ax in axes[-ncol:]:
        ax.set_xlabel('lag (s)  [+ = behavior leads]')
    fig.suptitle('Temporal kernels +/- 2 SEM across folds', fontweight='bold')
    plt.tight_layout()
    return savefig(fig, 'global_kernels', cfg)


# ---- 13.3 per-ROI figures ------------------------------------------------
def plot_roi_encoding(enc: RoiEncoding, cfg: Config,
                      features_to_show=('velocity', 'reversal', 'pumping', 'mean_curv')):
    """WHICH ROIs are behavior-coupled, and via WHICH feature / at WHICH lag."""
    s = enc.summary
    rois = list(s.index)
    cols = [roi_color(r, i) for i, r in enumerate(rois)]
    xs = np.arange(len(rois))
    nshow = [f for f in features_to_show if f in enc.feat_names]

    fig = plt.figure(figsize=(16, 11))
    gs = GridSpec(3, len(nshow), figure=fig, hspace=.5, wspace=.35)

    ax = fig.add_subplot(gs[0, :max(1, len(nshow) // 2)])
    ax.bar(xs - .2, s['r2_beh'], .4, yerr=s['sem_beh'], capsize=3, color=cols,
           label='behavior -> ROI')
    ax.bar(xs + .2, s['dR2_unique'], .4, color=cols, alpha=.5, hatch='//',
           label='unique vs AR')
    for i, r in enumerate(rois):
        ax.text(i - .2, s['r2_beh'].iloc[i], stars(s['q_shift'].iloc[i]),
                ha='center', va='bottom', fontsize=8)
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(rois, rotation=25, ha='right', fontsize=7)
    ax.set_ylabel('CV R2')
    ax.legend(fontsize=7)
    ax.set_title('per-ROI encoding (stars = BH-FDR on shift null)', fontsize=10)

    ax = fig.add_subplot(gs[0, max(1, len(nshow) // 2):])
    _heatmap(ax, enc.loo.loc[rois].to_numpy().astype(float), enc.feat_names, rois,
             title='unique feature contribution per ROI (LOO dR2)',
             cbar_label='dR2', annot=len(rois) * len(enc.feat_names) <= 120)

    for j, f in enumerate(nshow):
        ax = fig.add_subplot(gs[1, j])
        fi = enc.feat_names.index(f)
        for i, r in enumerate(rois):
            m, sd = enc.kernels[i, fi], enc.kernels_sem[i, fi]
            ax.plot(enc.lag_times, m, color=cols[i], lw=1.8,
                    label=r if j == 0 else None)
            ax.fill_between(enc.lag_times, m - 2 * sd, m + 2 * sd,
                            color=cols[i], alpha=.15)
        ax.axhline(0, color='k', lw=.7)
        ax.axvline(0, color='k', ls='--', lw=.8)
        ax.set_title(f'{f} kernel', fontsize=10)
        ax.set_xlabel('lag (s) [+ = behavior leads]')
        if j == 0:
            ax.set_ylabel('weight')
            ax.legend(fontsize=6)

    ax = fig.add_subplot(gs[2, :max(1, len(nshow) // 2)])
    peak = np.array([[enc.lag_times[np.nanargmax(np.abs(enc.kernels[i, enc.feat_names.index(f)]))]
                      for f in nshow] for i in range(len(rois))])
    for j, f in enumerate(nshow):
        ax.scatter(peak[:, j], xs + (j - len(nshow) / 2) * .12, s=60,
                   c=cols, marker=['o', 's', '^', 'D', 'v'][j % 5], label=f)
    ax.axvline(0, color='k', ls='--')
    ax.set_yticks(xs)
    ax.set_yticklabels(rois, fontsize=7)
    ax.set_xlabel('kernel peak lag (s)')
    ax.legend(fontsize=6)
    ax.set_title('WHEN each ROI couples to behavior', fontsize=10)

    ax = fig.add_subplot(gs[2, max(1, len(nshow) // 2):])
    _heatmap(ax, enc.solo.loc[rois].to_numpy().astype(float), enc.feat_names, rois,
             cmap='magma', title='single-feature CV R2 per ROI', cbar_label='R2')
    fig.suptitle('Per-ROI encoding: which ROIs track behavior, how, and when',
                 fontweight='bold')
    return savefig(fig, 'roi_encoding', cfg)


def plot_roi_lagged_corr(lc: dict, roi_names, feat_names, cfg: Config,
                         feature_focus='velocity'):
    """Model-free companion to the encoding model: lagged correlation maps."""
    fig = plt.figure(figsize=(15, 4.6))
    gs = GridSpec(1, 3, figure=fig, wspace=.35)

    ax = fig.add_subplot(gs[0, 0])
    _heatmap(ax, lc['r_best'], feat_names, roi_names, vlim=np.nanmax(np.abs(lc['r_best'])),
             title='max |r| across lags (signed)', cbar_label='r')
    if lc['q'] is not None:
        for i in range(lc['q'].shape[0]):
            for j in range(lc['q'].shape[1]):
                if lc['q'][i, j] < 0.05:
                    ax.text(j, i, '*', ha='center', va='center', fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    _heatmap(ax, lc['lag_best'] * (lc['lag_times'][1] - lc['lag_times'][0]),
             feat_names, roi_names, cmap='RdBu_r',
             vlim=np.nanmax(np.abs(lc['lag_times'])),
             title='lag of peak |r| (s)', cbar_label='s')

    ax = fig.add_subplot(gs[0, 2])
    m = feat_names.index(feature_focus)
    for i, r in enumerate(roi_names):
        ax.plot(lc['lag_times'], lc['r'][i, m], color=roi_color(r, i), lw=1.8, label=r)
    ax.axhline(0, color='k', lw=.7)
    ax.axvline(0, color='k', ls='--', lw=.8)
    ax.set(xlabel='lag (s) [+ = behavior leads]', ylabel='pearson r')
    ax.legend(fontsize=6)
    ax.set_title(f'{feature_focus} cross-correlation', fontsize=10)
    fig.suptitle('Per-ROI lagged correlation with behavior', fontweight='bold')
    return savefig(fig, 'roi_lagged_corr', cfg)


def plot_roi_time_resolved(traces: pd.DataFrame, features, enc: RoiEncoding,
                           des: Design, img: Imaging, cfg: Config,
                           feature_list=('velocity', 'pumping', 'mean_curv')):
    """
    'WHEN are they related?': sliding-window ROI-behavior correlation and local
    quality of the (globally cross-validated) encoding prediction.
    """
    rois = list(traces.columns)
    Y = traces.to_numpy()
    nrow = len(feature_list) + 1
    fig, axes = plt.subplots(nrow, 1, figsize=(14, 2.6 * nrow), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, f in zip(axes, feature_list):
        Wc, centers = windowed_corr(Y, features[f], img.dt, cfg.window_s, cfg.step_s)
        x = centers - img.t[img.enc_idx]
        im = ax.imshow(Wc, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1,
                       extent=[x[0], x[-1], len(rois), 0])
        ax.set_yticks(np.arange(len(rois)) + .5)
        ax.set_yticklabels(rois, fontsize=7)
        ax.axvline(0, color='k', ls='--')
        ax.set_title(f'windowed r with {f} ({cfg.window_s:.0f}s / {cfg.step_s:.0f}s step)',
                     fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.02, label='r')

    ax = axes[-1]
    for i, roi in enumerate(rois):
        if roi not in enc.preds:
            continue
        q, centers = windowed_prediction_quality(
            traces[roi].to_numpy()[des.rows], enc.preds[roi].to_numpy(),
            img.dt, cfg.window_s, cfg.step_s)
        ax.plot(centers + des.t_rel[0], q, color=roi_color(roi, i), lw=1.6, label=roi)
    ax.axhline(0, color='k', lw=.7)
    ax.axvline(0, color='k', ls='--')
    ax.set(xlabel='time from encounter (s)', ylabel='local r (data vs held-out fit)')
    ax.legend(fontsize=6, ncol=4)
    ax.set_title('when the behavior model actually works', fontsize=9)
    fig.suptitle('Time-resolved ROI <-> behavior coupling', fontweight='bold')
    plt.tight_layout()
    return savefig(fig, 'roi_time_resolved', cfg)


def plot_roi_event_triggered(traces: pd.DataFrame, features, img: Imaging,
                             cfg: Config, win_s: float = 30.0,
                             normalize: str = 'base'):
    """Per-ROI reversal-onset / forward-onset / pump-onset triggered averages."""
    rois = list(traces.columns)
    Y = traces.to_numpy()
    rev = features['reversal'] > 0
    on_rev, on_fwd = detect_onsets(rev)
    pump = features['pumping']
    on_pump, _ = detect_onsets(pump > np.nanpercentile(pump, 75))
    wn = int(round(win_s / img.dt))
    tl = np.arange(-wn, wn + 1) * img.dt

    events = [(on_rev, 'reversal onset'), (on_fwd, 'forward onset'),
              (on_pump, 'pumping-rate onset')]
    fig, axes = plt.subplots(2, len(events), figsize=(5 * len(events), 7.5),
                             sharex=True)
    for c, (ons, lab) in enumerate(events):
        E = event_triggered(Y, ons, wn, normalize)
        ax = axes[0, c]
        if E.size:
            for i, roi in enumerate(rois):
                m, s = eta_mean_sem(E[:, :, i])
                ax.plot(tl, m, color=roi_color(roi, i), lw=1.8, label=roi)
                ax.fill_between(tl, m - s, m + s, color=roi_color(roi, i), alpha=.2)
        ax.axvline(0, color='gray', ls='--')
        ax.axhline(0, color='k', lw=.6)
        ax.set_title(f'{lab} (n={E.shape[0] if E.size else 0})', fontsize=10)
        if c == 0:
            ax.set_ylabel('dR/R (baselined)')
            ax.legend(fontsize=6, ncol=2)

        ax = axes[1, c]
        if E.size:
            M = np.nanmean(E, 0).T                     # (n_roi, n_time)
            im = ax.imshow(M, aspect='auto', cmap='RdBu_r',
                           vmin=-np.nanmax(np.abs(M)), vmax=np.nanmax(np.abs(M)),
                           extent=[tl[0], tl[-1], len(rois), 0])
            ax.set_yticks(np.arange(len(rois)) + .5)
            ax.set_yticklabels(rois, fontsize=7)
            plt.colorbar(im, ax=ax, fraction=.03)
        ax.axvline(0, color='k', ls='--')
        ax.set_xlabel('time from onset (s)')
    fig.suptitle('Event-triggered 5-HT by ROI', fontweight='bold')
    plt.tight_layout()
    return savefig(fig, 'roi_event_triggered', cfg)


def plot_roi_state_comparison(traces: pd.DataFrame, features, cfg: Config):
    """Forward vs reversal ΔR/R per ROI (Mann-Whitney + rank-biserial)."""
    rois = list(traces.columns)
    rev = features['reversal'] > 0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2),
                             gridspec_kw={'width_ratios': [2, 1]})
    stats_rows = []
    data = []
    for roi in rois:
        x = traces[roi].to_numpy()
        st = mannwhitney_state(x, rev)
        st['roi'] = roi
        stats_rows.append(st)
        data += [x[~rev & np.isfinite(x)], x[rev & np.isfinite(x)]]
    bp = axes[0].boxplot(data, showfliers=False, patch_artist=True,
                         positions=np.arange(len(data)))
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(roi_color(rois[i // 2], i // 2))
        patch.set_alpha(1.0 if i % 2 == 0 else 0.45)
    axes[0].set_xticks(np.arange(0.5, len(data), 2))
    axes[0].set_xticklabels(rois, rotation=25, ha='right', fontsize=7)
    axes[0].set_ylabel('dR/R')
    axes[0].set_title('forward (solid) vs reversal (faded)', fontsize=10)

    df = pd.DataFrame(stats_rows).set_index('roi')
    df['q'] = bh_fdr(df['p'].to_numpy())
    axes[1].barh(range(len(df)), df['rbc'],
                 color=[roi_color(r, i) for i, r in enumerate(df.index)])
    for i, (r, row) in enumerate(df.iterrows()):
        axes[1].text(row['rbc'], i, ' ' + stars(row['q']), va='center', fontsize=8)
    axes[1].axvline(0, color='k', lw=.8)
    axes[1].set_yticks(range(len(df)))
    axes[1].set_yticklabels(df.index, fontsize=7)
    axes[1].set_xlabel('rank-biserial r (fwd > rev)')
    fig.suptitle('Reversal-state dependence per ROI', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'roi_state_comparison', cfg)
    return fig, df


def plot_quick_relationships(traces: pd.DataFrame, beh_df: pd.DataFrame, cfg: Config,
                             beh_keys=('vel', 'speed', 'mean_abs_curv',
                                       'head_angle', 'pump_rate'),
                             n_bins: int = 20):
    """Scatter + quantile-binned relationships for every ROI x behavior pair."""
    rois = list(traces.columns)
    fig, axes = plt.subplots(len(rois), len(beh_keys),
                             figsize=(3.1 * len(beh_keys), 2.7 * len(rois)),
                             squeeze=False)
    out = []
    for i, roi in enumerate(rois):
        y = traces[roi].to_numpy()
        for j, k in enumerate(beh_keys):
            ax = axes[i][j]
            st = binned_relationship(beh_df[k].to_numpy(), y, n_bins=n_bins,
                                     xlabel=k if i == len(rois) - 1 else '',
                                     ylabel=roi if j == 0 else '', ax=ax,
                                     color=roi_color(roi, i))
            out.append(dict(roi=roi, feature=k, r_binned=st['r'], p_binned=st['p']))
            ax.tick_params(labelsize=6)
    fig.suptitle('Quantile-binned ROI vs behavior relationships', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'roi_binned_relationships', cfg)
    return fig, pd.DataFrame(out)


def plot_pixel_encoding(pix: dict, img: Imaging, des: Design, cfg: Config,
                        rs: Optional[RoiSet] = None):
    r2_map = to_map(pix['r2'], img.pix_mask, pix['col_ok'])
    q_map = to_map(pix['q'], img.pix_mask, pix['col_ok'])
    amp_map = to_map(pix['amp'], img.pix_mask, pix['col_ok'])
    lag_map = to_map(np.where(pix['sig'], pix['peak_lag'], np.nan),
                     img.pix_mask, pix['col_ok'])
    sig_map = to_map(pix['sig'].astype(float), img.pix_mask, pix['col_ok'])

    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(3, 3, figure=fig, hspace=.35, wspace=.25)
    vr = max(np.nanpercentile(np.abs(r2_map[np.isfinite(r2_map)]), 99), 1e-3)

    ax = fig.add_subplot(gs[0, 0])
    _imshow_ref(ax, img.ref)
    if rs is not None:
        for i, roi in enumerate(rs.labels):
            ax.contour(rs.masks2d[roi].astype(float), levels=[.5],
                       colors=[roi_color(roi, i)], linewidths=1.2)
    ax.set_title('anatomy + ROI outlines', fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(r2_map, cmap=CMAP_R2, vmin=0, vmax=vr)
    ax.axis('off')
    ax.set_title('CV R2 (behavior -> pixel 5-HT)', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=.046)

    ax = fig.add_subplot(gs[0, 2])
    _imshow_ref(ax, img.ref)
    im = ax.imshow(np.ma.masked_invalid(np.where(sig_map > 0, r2_map, np.nan)),
                   cmap=CMAP_R2, vmin=0, vmax=vr, alpha=.9)
    ax.contour(np.nan_to_num(sig_map), levels=[.5], colors=[C_SIGNAL], linewidths=1)
    ax.set_title('significant pixels (FDR<0.05)', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=.046)

    ax = fig.add_subplot(gs[1, 0])
    va = np.nanpercentile(np.abs(amp_map[np.isfinite(amp_map)]), 98)
    im = ax.imshow(amp_map, cmap=CMAP_DIV, vmin=-va, vmax=va)
    ax.axis('off')
    ax.set_title(f'{pix["feature"]} kernel peak weight', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=.046)

    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(lag_map, cmap=CMAP_LAG, vmin=cfg.lag_min_s, vmax=cfg.lag_max_s)
    ax.axis('off')
    ax.set_title('peak lag (s), sig. pixels\nspatially coherent => biology', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=.046)

    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(-np.log10(q_map), cmap='viridis')
    ax.axis('off')
    ax.set_title('-log10 q (BH-FDR)', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=.046)

    ax = fig.add_subplot(gs[2, 0])
    ax.hist(pix['r2'], bins=60, color=C_SIGNAL, alpha=.85, label='observed')
    ax.hist(pix['null'].ravel(), bins=60, color='.6', alpha=.55,
            weights=np.full(pix['null'].size, 1 / cfg.n_shuffles_pixel),
            label='shift null')
    ax.axvline(0, color='k', lw=.8)
    ax.legend(fontsize=8)
    ax.set(xlabel='CV R2', ylabel='pixels')

    ax = fig.add_subplot(gs[2, 1])
    top = np.argsort(np.nan_to_num(pix['r2']))[::-1][:max(1, int(.05 * pix['r2'].size))]
    ax.plot(des.lag_times, pix['K'][top].T, color='.7', lw=.5, alpha=.5)
    ax.plot(des.lag_times, np.nanmean(pix['K'][top], 0), color='crimson', lw=2.5,
            label='top-5% mean')
    ax.plot(des.lag_times, np.nanmean(pix['K'], 0), color='navy', lw=2, label='all')
    ax.axhline(0, color='k', lw=.7)
    ax.axvline(0, color='k', ls='--', lw=.8)
    ax.legend(fontsize=8)
    ax.set(xlabel='lag (s)', ylabel='weight')

    ax = fig.add_subplot(gs[2, 2])
    if rs is not None:
        frac = []
        for roi in rs.labels:
            m = rs.masks2d[roi]
            sel = m.ravel()[np.flatnonzero(img.pix_mask.ravel())][pix['col_ok']]
            frac.append(np.nanmean(pix['sig'][sel]) if sel.any() else np.nan)
        ax.bar(range(len(rs.labels)), frac,
               color=[roi_color(r, i) for i, r in enumerate(rs.labels)])
        ax.set_xticks(range(len(rs.labels)))
        ax.set_xticklabels(rs.labels, rotation=30, ha='right', fontsize=7)
        ax.set_ylabel('fraction of pixels FDR<0.05')
        ax.set_title('significance by ROI', fontsize=10)
    fig.suptitle('Pixelwise encoding model (z-MIP)', fontweight='bold')
    return savefig(fig, 'pixel_encoding', cfg)


def plot_decoding(dec: dict, features, des: Design, img: Imaging, cfg: Config,
                  pix: Optional[dict] = None, target: str = 'velocity',
                  units: str = 'mm/s', rs: Optional[RoiSet] = None):
    fig = plt.figure(figsize=(15, 9))
    gs = GridSpec(3, 3, figure=fig, hspace=.45, wspace=.3)

    ax = fig.add_subplot(gs[0, :])
    ax.plot(des.t_rel, features[target][des.rows], color='k', lw=1.2,
            label=f'measured {target}')
    ax.plot(des.t_rel, dec[target]['pred'], color=C_DEC, lw=1.3,
            label=f'decoded from 5-HT (R2={dec[target]["r2"]:.3f})')
    ax.axhline(0, color='k', lw=.6)
    ax.axvline(0, color='k', ls='--')
    ax.set(ylabel=units, xlabel='time from encounter (s)')
    ax.legend(fontsize=9, ncol=2)

    ax = fig.add_subplot(gs[1, 0])
    ok = np.isfinite(dec[target]['pred'])
    ax.scatter(dec[target]['pred'][ok], features[target][des.rows][ok], s=6,
               alpha=.3, c=des.t_rel[ok], cmap='viridis')
    ax.set(xlabel='decoded', ylabel='measured')

    ax = fig.add_subplot(gs[1, 1])
    ks = list(dec)
    ax.bar(range(len(ks)), [dec[k]['r2'] for k in ks],
           yerr=[dec[k]['sem'] for k in ks], color=C_DEC, capsize=4)
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, rotation=30, fontsize=8)
    ax.set_ylabel('CV R2')
    ax.set_title('decodable behavior variables', fontsize=10)

    ax = fig.add_subplot(gs[1, 2])
    if 'null' in dec[target]:
        ax.hist(dec[target]['null'], bins=20, color='.6', alpha=.7, label='shift null')
        ax.axvline(dec[target]['r2'], color=C_DEC, lw=2.5, label='observed')
        ax.legend(fontsize=8)
        ax.set_title(f'p = {dec[target]["p_shift"]:.3g}', fontsize=10)
    ax.set_xlabel('CV R2')

    if pix is not None and dec[target]['wmap'] is not None \
            and dec[target]['wmap'].size == pix['col_ok'].sum():
        wmap = to_map(dec[target]['wmap'], img.pix_mask, pix['col_ok'])
        vw = np.nanpercentile(np.abs(wmap[np.isfinite(wmap)]), 98)
        ax = fig.add_subplot(gs[2, 0])
        im = ax.imshow(wmap, cmap=CMAP_DIV, vmin=-vw, vmax=vw)
        ax.axis('off')
        ax.set_title('decoder weights', fontsize=10)
        plt.colorbar(im, ax=ax, fraction=.046)

        ax = fig.add_subplot(gs[2, 1])
        _imshow_ref(ax, img.ref)
        ax.imshow(np.ma.masked_invalid(wmap), cmap=CMAP_DIV, vmin=-vw, vmax=vw,
                  alpha=.75)
        if rs is not None:
            for i, roi in enumerate(rs.labels):
                ax.contour(rs.masks2d[roi].astype(float), levels=[.5],
                           colors=[roi_color(roi, i)], linewidths=1)
        ax.set_title('decoder weights on anatomy', fontsize=10)

        ax = fig.add_subplot(gs[2, 2])
        ax.scatter(np.abs(dec[target]['wmap']), pix['r2'], s=5, alpha=.3, color='teal')
        rr = stats.spearmanr(np.abs(dec[target]['wmap']), pix['r2'],
                            nan_policy='omit').correlation
        ax.set(xlabel='|decoder weight|', ylabel='encoding R2')
        ax.set_title(f'encoding <-> decoding, rho={rr:.2f}', fontsize=10)
    else:
        ax = fig.add_subplot(gs[2, :])
        w = dec[target]['wmap']
        if w is not None:
            ax.bar(range(w.size), w, color='teal')
            ax.set_xlabel('channel (ROI)')
            ax.set_ylabel('decoder weight')
        ax.set_title('decoder weights (ROI channels)', fontsize=10)
    fig.suptitle(f'Decoding model (5-HT -> {target})', fontweight='bold')
    return savefig(fig, f'decoding_{target}', cfg)


# ===========================================================================
# 14. SUMMARY
# ===========================================================================
def summarize(glob_res: dict, enc: Optional[RoiEncoding], dec: dict,
              pix: Optional[dict], des: Design, cfg: Config,
              path: Optional[str] = None) -> pd.DataFrame:
    M = glob_res['models']
    rows = [
        dict(analysis='encoding: behavior -> bulk signal', r2=M['beh']['r2_mean'][0],
             sem=M['beh']['r2_sem'][0], p_shift=glob_res['p_sig']),
        dict(analysis='encoding: AR only', r2=M['ar']['r2_mean'][0],
             sem=M['ar']['r2_sem'][0], p_shift=np.nan),
        dict(analysis='encoding: AR + behavior', r2=M['ar_beh']['r2_mean'][0],
             sem=M['ar_beh']['r2_sem'][0], p_shift=np.nan),
        dict(analysis='UNIQUE behavior (dR2 vs AR)', r2=glob_res['dR2_unique'],
             sem=np.nan, p_shift=np.nan),
        dict(analysis='encoding: behavior -> d/dt signal',
             r2=M['beh_deriv']['r2_mean'][0], sem=M['beh_deriv']['r2_sem'][0],
             p_shift=glob_res['p_der']),
    ]
    for k, v in dec.items():
        rows.append(dict(analysis=f'decoding: 5-HT -> {k}', r2=v['r2'], sem=v['sem'],
                         p_shift=v.get('p_shift', np.nan)))
    if enc is not None:
        for roi, r in enc.summary.iterrows():
            rows.append(dict(analysis=f'encoding: behavior -> {roi}', r2=r['r2_beh'],
                             sem=r['sem_beh'], p_shift=r['p_shift'], q=r['q_shift'],
                             dR2_unique=r['dR2_unique'],
                             peak_lag_velocity=r['peak_lag_velocity']))
    df = pd.DataFrame(rows).set_index('analysis')

    print('\n================= SUMMARY =================')
    print(df.round(4).to_string())
    print(f'\nusable frames: {des.rows.size} ({des.rows.size * des.dt:.0f} s)')
    if pix is not None:
        print(f'pixels FDR<0.05: {pix["sig"].sum()} ({100 * pix["sig"].mean():.1f}%)')
    print('top single-feature predictors (bulk): ' + ', '.join(
        f'{k}={glob_res["solo"][k]:+.3f}'
        for k in sorted(glob_res['solo'], key=glob_res['solo'].get, reverse=True)[:4]))
    print('largest unique (LOO) contributions: ' + ', '.join(
        f'{k}={glob_res["loo"][k]:+.3f}'
        for k in sorted(glob_res['loo'], key=glob_res['loo'].get, reverse=True)[:4]))
    if enc is not None:
        sig = enc.summary.index[enc.summary['sig']].tolist()
        print(f'behavior-coupled ROIs (FDR<0.05): {sig or "none"}')
    if path:
        df.to_csv(path)
        print(f'[io] summary -> {path}')
    return df


__all__ = [n for n, v in list(globals().items())
           if not n.startswith('_') and (callable(v) or n.isupper()
                                         or n in ('Config',))]