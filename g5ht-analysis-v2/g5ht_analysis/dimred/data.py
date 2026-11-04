"""DimRedData: the (time x voxel) matrix plus everything needed to fit and validate components.

Conventions
    Y        (T, V) dR/R0 of the kept voxels on the FULL timeline; rows that are not fit rows are
             NaN; small NaN gaps inside fit rows are interpolated (``filled`` records where).
    scale    (V,) per-voxel divisor defining the fitting units ('noise': noise sigma -> SNR units).
    center   (V,) mean of Y/scale over fit rows (global centering keeps the encounter step).
    Every decomposition models   (Y - center*scale)/scale  ~=  temporal @ spatial_scaled
    and reports spatial maps back in dR/R0 units (spatial_scaled * scale).

Epoch balancing (``epoch_weighting``): the default 'union' builds the PCA subspace as the union of
each epoch's own reliable subspace (see methods.fit_pca), so small pre-encounter structure never
competes with large post-encounter variance. The row-weighting alternatives ('equal_samples',
'equal_variance' on signal variance) trade post-encounter fit for pre-encounter fit. Time courses
and variance-explained numbers are always computed on the unweighted data.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from scipy import ndimage, sparse

from .constants import EPOCH_CODES, ROI_ORDER, DimRedConfig  # NB: ROI_ORDER here differs from
# g5ht_processing.preproc.access.ROI_ORDER and the old behavior toolkit (three historical orders); kept unchanged.



@dataclass
class DimRedData:
    Y: np.ndarray                    # (T, V) float32 dR/R0, NaN outside fit rows
    fit_rows: np.ndarray             # (T,) bool
    scale: np.ndarray                # (V,)
    center: np.ndarray               # (V,) scaled-units mean over fit rows
    epoch: np.ndarray                # (T,) int8: 0 pre, 1 post, -1 transition
    t_s: np.ndarray                  # (T,)
    fps: float
    encounter_frame: Optional[int]
    zyx: np.ndarray                  # (V, 3) indices on `grid_shape`
    grid_shape: tuple                # (Z, H, W) of the (possibly pooled) grid
    voxel_um: np.ndarray             # (3,) z, y, x size in um
    noise_sigma: np.ndarray          # (V,) per-sample noise of the fitted signal, dR/R0 units
    weight: np.ndarray               # (V,) preprocessing noise weights (1/sigma^2, median 1)
    cfg: DimRedConfig
    roi: Optional[np.ndarray] = None            # (V,) int label (0 = none)
    roi_names: list = field(default_factory=list)
    anat: Optional[np.ndarray] = None           # (Z, H, W) RFP reference for map backgrounds
    tissue: Optional[np.ndarray] = None         # (Z, H, W) valid grid mask
    filled: Optional[np.ndarray] = None         # (T, V) bool interpolated samples (sparse use)
    qc: Dict[str, np.ndarray] = field(default_factory=dict)
    behavior: Dict[str, np.ndarray] = field(default_factory=dict)
    name: str = 'dataset'
    out_dir: Optional[str] = None
    spatial_half: Optional[np.ndarray] = None   # (V,) 0/1 checkerboard split
    time_block: Optional[np.ndarray] = None     # (T,) block index (-1 = not a fit row)
    test_ok: Optional[np.ndarray] = None        # (T,) False within gap_s of a block edge
    epoch_ranks: Optional[Dict[str, int]] = None  # per-epoch reliable ranks (SVCA) for 'union' PCA
    voxel_qc: Dict[str, np.ndarray] = field(default_factory=dict)  # (V,) preprocessing QC maps
    baseline_window: Optional[tuple] = None     # preprocess baseline window (start, stop) frames
    window: str = 'all'                         # which window the fit rows describe
    smooth_um: float = 0.0                      # spatial Gaussian sigma applied (um)
    trend: Optional[np.ndarray] = None          # (T, V) removed slow trend when detrended (dR/R0 units)

    # ------------------------------------------------------------------ basic properties
    @property
    def T(self):
        return self.Y.shape[0]

    @property
    def V(self):
        return self.Y.shape[1]

    @property
    def coords_um(self) -> np.ndarray:
        return self.zyx * self.voxel_um[None]

    @property
    def ap_um(self) -> np.ndarray:
        """Anterior-posterior coordinate (x of the straightened worm), relative to the nerve ring
        centroid when that ROI exists (a landmark comparable across worms)."""
        x = self.zyx[:, 2] * self.voxel_um[2]
        if self.roi is not None and 'nerve_ring' in self.roi_names:
            lab = self.roi_names.index('nerve_ring') + 1
            if (self.roi == lab).any():
                return x - x[self.roi == lab].mean()
        return x - x.min()

    def epoch_rows(self, epoch: Optional[str] = None) -> np.ndarray:
        r = self.fit_rows.copy()
        if epoch is not None:
            r &= self.epoch == EPOCH_CODES[epoch]
        return r

    # ------------------------------------------------------------------ design matrices
    def scaled(self, rows: np.ndarray, cols=None, center: str = 'global') -> np.ndarray:
        """(Y - center*scale)/scale for the given rows; center='epoch' removes each epoch's mean."""
        cols = slice(None) if cols is None else cols
        X = (self.Y[rows][:, cols] / self.scale[cols]) - self.center[cols]
        if center == 'epoch':
            ep = self.epoch[rows]
            for e in np.unique(ep):
                m = ep == e
                X[m] -= X[m].mean(0, keepdims=True)
        elif center == 'rows':
            X -= X.mean(0, keepdims=True)
        return X.astype(np.float32, copy=False)

    def row_weights(self, rows: np.ndarray, weighting: Optional[str] = None) -> np.ndarray:
        """Per-row fitting weights implementing epoch balancing."""
        weighting = weighting or self.cfg.epoch_weighting
        rows_idx = np.flatnonzero(rows) if rows.dtype == bool else np.asarray(rows)
        w = np.ones(len(rows_idx), np.float32)
        if weighting in ('none', 'union'):          # 'union' balances via subspaces, not row weights
            return w
        ep = self.epoch[rows_idx]
        codes = [c for c in np.unique(ep)]
        for c in codes:
            m = ep == c
            n = m.sum()
            if n == 0:
                continue
            if weighting == 'equal_samples':
                w[m] = 1.0 / np.sqrt(n)
            elif weighting == 'equal_variance':
                v = self._epoch_var.get(int(c), 1.0)
                w[m] = 1.0 / np.sqrt(n * max(v, 1e-12))
            else:
                raise ValueError(f'unknown epoch_weighting {weighting!r}')
        return w / np.sqrt(np.mean(w ** 2))          # keep overall scale comparable

    def design(self, rows: Optional[np.ndarray] = None, weighting: Optional[str] = None,
               cols=None, center: str = 'global'):
        """Weighted, scaled, centered fitting matrix.

        Returns:
            M (n_rows, V) float32, row index array, row weights
        """
        rows = self.fit_rows if rows is None else rows
        idx = np.flatnonzero(rows) if rows.dtype == bool else np.asarray(rows)
        X = self.scaled(idx, cols, center)
        w = self.row_weights(idx, weighting)
        return X * w[:, None], idx, w

    def _init_epoch_var(self):
        """Within-epoch SIGNAL variance (scaled units) used by 'equal_variance' weighting.

        Total epoch variance minus the noise variance expected from the noise model
        (sum over voxels of (noise_sigma/scale)^2), floored at 5% of the total. Balancing on total
        variance would be dominated by noise, which is the same in both epochs, and so would not
        protect a small pre-encounter signal."""
        self._epoch_var = {}
        self._epoch_var_total = {}
        noise_tot = float(((self.noise_sigma / self.scale) ** 2).sum())
        for name, c in EPOCH_CODES.items():
            r = self.fit_rows & (self.epoch == c)
            if r.sum() > 2:
                X = self.scaled(np.flatnonzero(r), center='rows')
                tot = float((X ** 2).sum(1).mean())
                self._epoch_var_total[c] = tot
                self._epoch_var[c] = max(tot - noise_tot, 0.05 * tot)

    # ------------------------------------------------------------------ helpers
    def to_volume(self, values: np.ndarray, fill=np.nan) -> np.ndarray:
        """(V,) -> (Z, H, W) on the data grid."""
        vol = np.full(self.grid_shape, fill, dtype=np.result_type(values.dtype, np.float32))
        vol[tuple(self.zyx.T)] = values
        return vol

    def blocks(self, n_folds: int = 2):
        """Assign contiguous time blocks among fit rows -> fold id per row (-1 = not a fit row)."""
        return np.where(self.time_block >= 0, self.time_block % n_folds, -1)

    def split_rows(self, fold: int, n_folds: int = 2, epoch: Optional[str] = None):
        """(train_rows, test_rows) bool masks for blocked CV; test rows avoid block edges."""
        f = self.blocks(n_folds)
        base = self.epoch_rows(epoch)
        test = base & (f == fold) & self.test_ok
        train = base & (f != fold) & (f >= 0)
        return train, test

    def summary(self) -> dict:
        return {'name': self.name, 'T': self.T, 'V': self.V, 'n_fit_rows': int(self.fit_rows.sum()),
                'n_pre': int((self.fit_rows & (self.epoch == 0)).sum()),
                'n_post': int((self.fit_rows & (self.epoch == 1)).sum()),
                'encounter_frame': self.encounter_frame, 'fps': self.fps, 'grid_shape': list(self.grid_shape),
                'voxel_um': self.voxel_um.tolist(), 'scaling': self.cfg.scaling,
                'epoch_weighting': self.cfg.epoch_weighting, 'pool': list(self.pool),
                'smooth_um': float(self.smooth_um), 'window': self.window,
                'detrend_s': self.cfg.detrend_s, 'baseline_window': list(self.baseline_window) if self.baseline_window else None}

    @property
    def pool(self):
        return tuple(int(v) for v in getattr(self, '_pool', self.cfg.pool))

    def epoch_seconds(self, epoch: str) -> float:
        return float(self.epoch_rows(epoch).sum() / self.fps)


# ======================================================================== construction
def _pool_matrix(zyx: np.ndarray, pool, w: np.ndarray):
    """Sparse (V, Vp) weighted-average pooling matrix and pooled coordinates."""
    pz, py, px = pool
    key = np.stack([zyx[:, 0] // pz, zyx[:, 1] // py, zyx[:, 2] // px], 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    P = sparse.csr_matrix((w, (np.arange(len(zyx)), inv)), shape=(len(zyx), len(uniq)))
    colsum = np.asarray(P.sum(0)).ravel()
    P = P @ sparse.diags(1.0 / np.maximum(colsum, 1e-12))
    return P.tocsr(), uniq, inv


def auto_pool(sigma_vox) -> tuple:
    """Pooling that follows the smoothing scale (no information left below ~sigma)."""
    sz, sy, sx = np.broadcast_to(np.asarray(sigma_vox, float), (3,))
    inplane = max(sy, sx)
    if inplane >= 3:
        return (2 if sz >= 2 else 1, 3, 3)
    if inplane >= 2:
        return (2 if sz >= 2 else 1, 2, 2)
    if inplane >= 1:
        return (1, 2, 2)
    return (1, 1, 1)


_DIFF_RATIO = {}


def diff_ratio(lowpass_hz, fps: float, n: int = 20000, seed: int = 0) -> float:
    """std(first differences)/sqrt(2) relative to std for white noise after the preprocessing
    low-pass (1.0 without a filter); converts ``diff_sigma`` of filtered data into in-band noise."""
    key = (None if lowpass_hz is None else round(float(lowpass_hz), 4), round(float(fps), 4))
    if key not in _DIFF_RATIO:
        if lowpass_hz is None:
            _DIFF_RATIO[key] = 1.0
        else:
            from g5ht_processing.preproc.noise import diff_sigma
            from g5ht_processing.preproc.temporal import lowpass
            x = np.random.default_rng(seed).normal(0, 1, (n, 4)).astype(np.float32)
            y = lowpass(x, fps, lowpass_hz)
            _DIFF_RATIO[key] = float(np.mean(diff_sigma(y) / np.nanstd(y, 0)))
    return _DIFF_RATIO[key]


def noise_from_data(Y: np.ndarray, rows: np.ndarray, lowpass_hz, fps: float) -> np.ndarray:
    """(V,) in-band noise sigma of a (T, V) signal estimated from its own first differences on
    the fit rows (robust MAD); used after smoothing/pooling, when a noise model propagated under
    the independent-voxel assumption would be badly wrong."""
    from g5ht_processing.preproc.noise import diff_sigma
    idx = np.flatnonzero(rows)
    # only consecutive fit rows contribute differences
    keep = np.r_[False, np.diff(idx) == 1]
    Yd = Y[idx]
    d = np.diff(Yd, axis=0)[keep[1:]]
    with np.errstate(all='ignore'):
        med = np.nanmedian(d, axis=0)
        mad = np.nanmedian(np.abs(d - med), axis=0)
    sig = (1.4826 * mad / np.sqrt(2)).astype(np.float32)
    return (sig / diff_ratio(lowpass_hz, fps)).astype(np.float32)


def window_rows(T: int, frame_ok, encounter_frame, fps: float, window: str, cfg: DimRedConfig) -> np.ndarray:
    """Fit rows for an analysis window: 'all' | 'peri' | 'pre' | 'post'."""
    rows = np.asarray(frame_ok, bool).copy()
    if window == 'all' or encounter_frame is None:
        return rows
    fr = np.arange(T)
    if window == 'post':
        rows &= fr >= encounter_frame
    elif window == 'pre':
        rows &= fr < encounter_frame
    elif window == 'peri':
        a, b = cfg.peri_s
        rows &= (fr >= encounter_frame + int(round(a * fps))) & (fr < encounter_frame + int(round(b * fps)))
    else:
        raise ValueError(f'unknown window {window!r}')
    return rows


def from_arrays(Y4: np.ndarray, valid: np.ndarray, t_s: np.ndarray, fps: float, frame_ok: np.ndarray,
                encounter_frame: Optional[int], noise_map: np.ndarray, weight_map: np.ndarray,
                cfg: Optional[DimRedConfig] = None, voxel_um=(1.08, 1.08, 1.08), lowpass_hz=None,
                roi_grid: Optional[np.ndarray] = None, roi_names=None, anat=None, qc=None,
                behavior=None, name='dataset', out_dir=None, voxel_qc_maps=None,
                tissue_grid: Optional[np.ndarray] = None, smooth_um: Optional[float] = None,
                pool=None, baseline_window=None, n_jobs: int = 8, verbose: bool = False) -> DimRedData:
    """Build DimRedData from in-memory arrays (used by from_preprocessed, the scale sweep and tests).

    Args:
        Y4: (T, Z, H, W) signal (dR/R0), NaN = invalid.
        valid: (Z, H, W) voxel validity.
        noise_map: (Z, H, W) per-sample high-frequency noise sigma (dRR0 - dRR0_filtered).
        lowpass_hz: cutoff of the signal's low-pass (None = unfiltered); converts the
            high-frequency noise sigma into the noise remaining in the fitted band.
        smooth_um: NaN-aware 3-D Gaussian sigma (um) applied to every frame before pooling
            (None -> cfg.smooth_um or 0). pool: override of cfg.pool / auto pooling.
        baseline_window: preprocess (start, stop) frames of the baseline (for coding directions).
    """
    cfg = cfg or DimRedConfig()
    from g5ht_processing.preproc.spatial import nan_gaussian, sigma_vox
    from g5ht_processing.preproc.temporal import interpolate_gaps

    T = Y4.shape[0]
    vox = np.asarray(voxel_um, float)
    grid = tuple(valid.shape)
    sig_um = float(cfg.smooth_um or 0.0) if smooth_um is None else float(smooth_um)
    svox = sigma_vox(sig_um, vox) if sig_um > 0 else np.zeros(3)
    log = print if verbose else (lambda *a, **k: None)

    # ---- spatial smoothing (per frame; invalid voxels stay NaN and never contribute)
    smoothed = bool((svox > 0).any())
    if smoothed:
        from concurrent.futures import ThreadPoolExecutor
        Ys = np.empty(Y4.shape, np.float32)
        inval = ~np.asarray(valid, bool)

        def _sm(t0):
            for t in range(t0, min(T, t0 + 16)):
                fr = nan_gaussian(np.asarray(Y4[t], np.float32), svox, 0.3)
                fr[inval] = np.nan
                Ys[t] = fr
        with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ex:
            list(ex.map(_sm, range(0, T, 16)))
        Y4 = Ys
        del Ys
        log(f'[dimred] smoothed sigma={sig_um:g} um (vox {np.round(svox, 2).tolist()})')

    # ---- pooling choice
    if pool is None:
        pool = tuple(cfg.pool)
        if cfg.auto_pool and smoothed and tuple(cfg.pool) == (1, 1, 1):
            pool = auto_pool(svox)
    pool = tuple(int(v) for v in pool)

    zyx = np.argwhere(valid)
    Y = Y4[:, valid].astype(np.float32)                      # (T, V)
    noise = np.asarray(noise_map)[valid].astype(np.float32)
    wvox = np.asarray(weight_map)[valid].astype(np.float32)
    rows = window_rows(T, frame_ok, encounter_frame, fps, cfg.window, cfg)
    # voxel coverage on fit rows
    fin = np.isfinite(Y[rows]).mean(0) if rows.any() else np.zeros(Y.shape[1])
    keep = fin >= cfg.min_finite
    vqc_all = {k: np.asarray(m)[valid].astype(np.float32) for k, m in (voxel_qc_maps or {}).items()}
    if cfg.min_coherence is not None and 'coherence' in vqc_all:
        keep &= vqc_all['coherence'] >= cfg.min_coherence
    if cfg.min_snr is not None and 'snr_map' in vqc_all:
        keep &= vqc_all['snr_map'] >= cfg.min_snr
    for key, thr in (('rfp_excess', cfg.max_rfp_excess), ('patch_bad_frac', cfg.max_patch_bad_frac),
                     ('nuisance_var_frac', cfg.max_nuisance_frac)):
        if thr is not None and key in vqc_all:
            keep &= ~(vqc_all[key] > thr)
    # posture coupling per voxel (max |r| of the high-passed trace with the posture PCs): a QC map, and an
    # optional cut; computed on the fit rows before pooling
    pcs = (behavior or {}).get('posture_pc')
    if pcs is not None and np.ndim(pcs) == 2 and rows.sum() > 30:
        from g5ht_processing.preproc.temporal import highpass
        Yh = highpass(np.where(rows[:, None], Y, np.nan).astype(np.float32), fps, 1 / 60.0)
        Ph = highpass(np.where(rows[:, None], np.asarray(pcs, np.float32)[:T], np.nan), fps, 1 / 60.0)
        okp = np.isfinite(Ph).all(1) & rows
        with np.errstate(all='ignore'):
            Yc = np.where(np.isfinite(Yh[okp]), Yh[okp], 0.0)
            Yc = Yc - Yc.mean(0)
            Pc = Ph[okp] - Ph[okp].mean(0)
            num = Pc.T @ Yc                                                  # (4, V)
            den = np.sqrt((Pc ** 2).sum(0))[:, None] * np.sqrt((Yc ** 2).sum(0))[None]
            vqc_all['posture_r'] = np.nanmax(np.abs(num / np.maximum(den, 1e-12)), axis=0).astype(np.float32)
        if cfg.max_posture_r is not None:
            keep &= ~(vqc_all['posture_r'] > cfg.max_posture_r)
    log(f'[dimred] voxel selection: {int(keep.sum())} / {len(keep)} valid voxels kept'
        + (f' (coherence >= {cfg.min_coherence})' if cfg.min_coherence is not None else '')
        + (f' (snr >= {cfg.min_snr})' if cfg.min_snr is not None else '')
        + ''.join(f' ({k} <= {v})' for k, v in (('rfp_excess', cfg.max_rfp_excess), ('patch_bad_frac', cfg.max_patch_bad_frac),
                                              ('nuisance', cfg.max_nuisance_frac), ('posture_r', cfg.max_posture_r)) if v is not None))
    Y, zyx, noise, wvox = Y[:, keep], zyx[keep], noise[keep], wvox[keep]
    vqc = {k: v[keep] for k, v in vqc_all.items()}
    roi_v = roi_grid[tuple(zyx.T)] if roi_grid is not None else None
    tissue_full = (np.asarray(tissue_grid, bool) if tissue_grid is not None else np.zeros(grid, bool)) | valid

    # ---- optional pooling (weighted by preprocessing noise weights)
    if pool != (1, 1, 1):
        wts = np.where(np.isfinite(wvox) & (wvox > 0), wvox, 1.0)
        P, uniq, inv = _pool_matrix(zyx, pool, wts)
        vqc = {k: np.asarray(v @ P).ravel().astype(np.float32) for k, v in vqc.items()}
        Yz = np.where(np.isfinite(Y), Y, 0.0)
        Wf = np.isfinite(Y).astype(np.float32)
        num = np.asarray(Yz @ P)
        den = np.asarray(Wf @ P)
        with np.errstate(all='ignore'):
            Y = (num / den).astype(np.float32)
        Y[den < 0.5] = np.nan
        # noise of a weighted mean of n voxels (assumes independent noise; conservative lower bound)
        nsum = np.asarray((sparse.diags(noise ** 2) @ P.multiply(P)).sum(0)).ravel()
        noise = np.sqrt(nsum).astype(np.float32)
        wvox = np.asarray((P > 0).astype(np.float32).T @ wts).ravel()   # summed weights per pooled voxel
        if roi_v is not None:
            roi_p = np.zeros(len(uniq), int)
            for j in range(len(uniq)):
                labs = roi_v[inv == j]
                if labs.size:
                    vals, cnt = np.unique(labs, return_counts=True)
                    roi_p[j] = vals[np.argmax(cnt)]
            roi_v = roi_p
        zyx = uniq
        pz, py, px = pool
        grid = (int(np.ceil(grid[0] / pz)), int(np.ceil(grid[1] / py)), int(np.ceil(grid[2] / px)))
        vox = vox * np.array(pool, float)
        if anat is not None:
            anat = _block_mean(anat, pool)
        tissue_full = _block_mean(tissue_full.astype(np.float32), pool) > 0
        log(f'[dimred] pooled {pool} -> {len(uniq)} voxels')

    # ---- fill short NaN gaps within fit rows; longer gaps -> voxel mean (recorded) and frames with
    # too many such samples leave the fit set
    Yf = Y[rows]
    Yfill, filled = interpolate_gaps(Yf, max(1, int(round(cfg.max_fill_s * fps))))
    still = ~np.isfinite(Yfill)
    if still.any():
        frac_row = still.mean(1)
        bad_rows = frac_row > 0.2
        if bad_rows.any():
            idx_rows = np.flatnonzero(rows)
            rows[idx_rows[bad_rows]] = False
            Yfill, filled, still = Yfill[~bad_rows], filled[~bad_rows], still[~bad_rows]
            log(f'[dimred] {int(bad_rows.sum())} frames dropped (> 20% unfillable samples)')
        if still.any():
            colmean = np.nanmean(Yfill, 0)
            colmean = np.where(np.isfinite(colmean), colmean, 0.0)
            Yfill[still] = np.take(colmean, np.nonzero(still)[1])
    Yout = np.full(Y.shape, np.nan, np.float32)
    Yout[rows] = Yfill
    filled_full = np.zeros(Y.shape, bool)
    filled_full[rows] = filled | still
    del Y, Yf

    # ---- optional slow detrending (running percentile over the full timeline, NaN outside rows)
    trend = None
    if cfg.detrend_s:
        from g5ht_processing.preproc.temporal import detrend_slow
        det, trend = detrend_slow(Yout, fps, float(cfg.detrend_s), 20.0)
        Yout = det
        log(f'[dimred] detrended: running 20th percentile over {cfg.detrend_s:g} s removed')

    # ---- noise in the fitted band
    if smoothed or pool != (1, 1, 1):
        noise_fit = noise_from_data(Yout, rows, lowpass_hz, fps) if rows.sum() > 20 else noise
    elif lowpass_hz is not None:
        nyq = fps / 2.0
        band = lowpass_hz / max(nyq - lowpass_hz, 1e-6)
        noise_fit = noise * np.sqrt(band)
    else:
        noise_fit = noise
    noise_fit = np.where(np.isfinite(noise_fit) & (noise_fit > 0), noise_fit, np.nanmedian(noise_fit))

    # ---- scaling
    if cfg.scaling == 'noise':
        scale = noise_fit.copy()
    elif cfg.scaling == 'zscore':
        scale = np.nanstd(Yout[rows], 0)
    elif cfg.scaling == 'none':
        scale = np.ones(Yout.shape[1], np.float32)
    else:
        raise ValueError(f'unknown scaling {cfg.scaling!r}')
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, np.nanmedian(scale)).astype(np.float32)
    if cfg.scaling != 'none' and cfg.scale_floor_pct:
        scale = np.maximum(scale, np.percentile(scale, cfg.scale_floor_pct)).astype(np.float32)
    center = np.nanmean(Yout[rows] / scale, 0).astype(np.float32)

    # ---- epochs
    epoch = np.ones(T, np.int8)
    if encounter_frame is not None:
        epoch[:encounter_frame] = EPOCH_CODES['pre']
        if cfg.guard_s > 0:
            g = int(round(cfg.guard_s * fps))
            epoch[max(0, encounter_frame - g):encounter_frame + g] = EPOCH_CODES['transition']

    # ---- tissue grid (for edge distances): the preprocessing tissue mask (the valid-voxel mask can
    # be fragmented, which would make every voxel look like an edge voxel), pooled alongside the data
    tissue = np.asarray(tissue_full, bool).copy()
    tissue[tuple(zyx.T)] = True
    half = checkerboard_halves(zyx, cfg.split_block, cfg.split_guard)

    d = DimRedData(Y=Yout, fit_rows=rows, scale=scale, center=center, epoch=epoch, t_s=np.asarray(t_s, float),
                   fps=float(fps), encounter_frame=encounter_frame, zyx=zyx.astype(np.int32), grid_shape=grid,
                   voxel_um=vox, noise_sigma=noise_fit.astype(np.float32), weight=wvox.astype(np.float32), cfg=cfg,
                   roi=roi_v, roi_names=list(roi_names or []), anat=anat, tissue=tissue, filled=filled_full,
                   qc=qc or {}, behavior=behavior or {}, name=name, out_dir=out_dir,
                   spatial_half=half.astype(np.int8), voxel_qc=vqc,
                   baseline_window=tuple(baseline_window) if baseline_window else None, window=cfg.window,
                   smooth_um=sig_um, trend=trend)
    d._pool = pool
    _assign_blocks(d)
    d._init_epoch_var()
    return d


def restrict_rows(d: DimRedData, rows: np.ndarray, window: str = 'custom') -> DimRedData:
    """A copy of ``d`` whose fit rows are ``d.fit_rows & rows``; center, time blocks and epoch
    variances are recomputed (they are baked into the data), the scale is kept so maps of every
    window stay comparable."""
    import copy
    rows = d.fit_rows & np.asarray(rows, bool)
    Y = np.where(rows[:, None], d.Y, np.nan).astype(np.float32)
    center = np.nanmean(Y[rows] / d.scale, 0).astype(np.float32) if rows.any() else d.center.copy()
    cfg = copy.copy(d.cfg)
    cfg.window = window
    e = DimRedData(Y=Y, fit_rows=rows, scale=d.scale, center=center, epoch=d.epoch, t_s=d.t_s, fps=d.fps,
                   encounter_frame=d.encounter_frame, zyx=d.zyx, grid_shape=d.grid_shape, voxel_um=d.voxel_um,
                   noise_sigma=d.noise_sigma, weight=d.weight, cfg=cfg, roi=d.roi, roi_names=d.roi_names,
                   anat=d.anat, tissue=d.tissue, filled=d.filled, qc=d.qc, behavior=d.behavior, name=d.name,
                   out_dir=d.out_dir, spatial_half=d.spatial_half, voxel_qc=d.voxel_qc,
                   baseline_window=d.baseline_window, window=window, smooth_um=d.smooth_um, trend=d.trend)
    e._pool = d.pool
    _assign_blocks(e)
    e._init_epoch_var()
    return e


def checkerboard_halves(zyx: np.ndarray, block, guard: int = 1) -> np.ndarray:
    """(V,) 0/1 checkerboard of (z, y, x) voxel blocks; voxels within ``guard`` voxels of an in-plane
    block border get -1 (in neither half), so the two halves never touch and cannot share the
    spatially-correlated noise of binning / registration resampling."""
    bz, by, bx = block
    half = ((zyx[:, 0] // bz) + (zyx[:, 1] // by) + (zyx[:, 2] // bx)) % 2
    if guard > 0:
        ry, rx = zyx[:, 1] % by, zyx[:, 2] % bx
        edge = (ry < guard) | (ry >= by - guard) | (rx < guard) | (rx >= bx - guard)
        if bz > 1:
            rz = zyx[:, 0] % bz
            edge |= (rz < min(guard, bz // 2)) if bz > 2 else np.zeros(len(zyx), bool)
        half = np.where(edge, -1, half)
    return half.astype(np.int8)


def _block_mean(img, pool):
    pz, py, px = pool
    Z, H, W = img.shape
    Zp, Hp, Wp = int(np.ceil(Z / pz)), int(np.ceil(H / py)), int(np.ceil(W / px))
    pad = np.full((Zp * pz, Hp * py, Wp * px), np.nan, np.float32)
    pad[:Z, :H, :W] = img
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return np.nanmean(pad.reshape(Zp, pz, Hp, py, Wp, px), axis=(1, 3, 5))


def _assign_blocks(d: DimRedData):
    """Contiguous time blocks of ~block_s over fit rows, restarting at the encounter so that no
    block straddles the two epochs; test_ok excludes gap_s at block edges."""
    T = d.T
    blen = max(4, int(round(d.cfg.block_s * d.fps)))
    gap = int(round(d.cfg.gap_s * d.fps))
    block = np.full(T, -1, np.int32)
    test_ok = np.zeros(T, bool)
    b = 0
    starts = [0] + ([d.encounter_frame] if d.encounter_frame is not None and 0 < d.encounter_frame < T else []) + [T]
    for s, e in zip(starts[:-1], starts[1:]):
        for b0 in range(s, e, blen):
            b1 = min(b0 + blen, e)
            block[b0:b1] = b
            test_ok[b0 + gap:max(b0 + gap, b1 - gap)] = True
            b += 1
    block[~d.fit_rows] = -1
    d.time_block = block
    d.test_ok = test_ok & d.fit_rows


def load_inputs(target: str, cfg: Optional[DimRedConfig] = None, load_behavior: bool = True,
                verbose: bool = True) -> dict:
    """Read everything dimred needs from a g5ht_preproc output (one pass over the 4-D signal)."""
    cfg = cfg or DimRedConfig()
    from g5ht_processing.preproc import io as pio

    out_dir = pio.out_dir_from(target)
    pp = pio.load_preprocessed(out_dir)
    if not hasattr(pp, 'meta'):
        raise RuntimeError('legacy (v1) preprocessing output; re-run run_preprocess.py first')
    log = print if verbose else (lambda *a, **k: None)
    log(f'[dimred] loading {cfg.signal} from {pio.output_path(out_dir)}')
    Y4 = pp.array(cfg.signal)[...]
    valid = pp.valid_mask
    params = pp.meta['params']
    lp = params.get('lowpass_hz') if cfg.signal == 'dRR0_filtered' else None

    # ROI labels (anatomical) on the binned grid
    roi_grid, roi_names = None, []
    try:
        from g5ht_processing.preproc.access import load_roi
        roi_full, names = load_roi(out_dir)
        b = int(params['bin_hw'])
        Z, Hb, Wb = valid.shape
        fr = np.zeros((len(names) + 1, Z, Hb, Wb), np.float32)
        for i in range(1, len(names) + 1):
            fr[i] = _roi_frac(roi_full == i, b, (Z, Hb, Wb))
        fr[0] = 0.25                                       # need >25% coverage to assign a label
        roi_grid = np.argmax(fr, 0).astype(np.int16)
        roi_names = list(names)
    except Exception as e:  # noqa: BLE001
        log(f'[dimred] no ROI labels ({type(e).__name__}: {e})')

    qc = _qc_traces(pp)
    beh = {k[4:]: np.asarray(pp.array(k)[...], float) for k in pp.keys() if k.startswith('beh_')}
    if load_behavior and not beh:                          # older outputs: reopen the NIR files (slow)
        from g5ht_processing.preproc.context import behavior_signals, load_behavior_safe
        bo = load_behavior_safe(out_dir, verbose=False)
        if bo is not None:
            beh = {k: v for k, v in behavior_signals(bo, len(pp.t_s)).items() if v is not None}
            vel = getattr(bo, 'velocity_confocal', None)
            if vel is not None:
                v = np.asarray(vel, float).ravel()[:len(pp.t_s)]
                beh['velocity'] = np.concatenate([v, np.full(len(pp.t_s) - len(v), np.nan)])
    vq = {k: getattr(pp, k) for k in ('rfp_excess', 'bad_sample_frac', 'coherence_map', 'snr_map', 'patch_bad_frac',
                                      'nuisance_var_frac') if pp.has(k)}
    if 'coherence_map' in vq:
        vq['coherence'] = vq.pop('coherence_map')
    return dict(Y4=Y4, valid=valid, t_s=pp.t_s, fps=pp.fps, frame_ok=pp.frame_ok, encounter_frame=pp.encounter_frame,
                noise_map=pp.noise_map, weight_map=pp.weight,
                voxel_um=tuple(pp.meta.get('voxel_size_um_zyx') or (1.08, 1.08, 1.08)), lowpass_hz=lp,
                roi_grid=roi_grid, roi_names=roi_names, anat=pp.rfp_ref, qc=qc, behavior=beh,
                name=os.path.basename(out_dir.rstrip('/')), out_dir=out_dir, voxel_qc_maps=vq,
                tissue_grid=(pp.tissue_frac >= params.get('min_tissue_frac', 0.5)) if pp.has('tissue_frac') else None,
                baseline_window=(pp.meta.get('baseline') or {}).get('window'))


def from_inputs(inputs: dict, cfg: Optional[DimRedConfig] = None, smooth_um: Optional[float] = None,
                pool=None, verbose: bool = True) -> DimRedData:
    cfg = cfg or DimRedConfig()
    d = from_arrays(cfg=cfg, smooth_um=smooth_um, pool=pool, verbose=verbose, **inputs)
    if verbose:
        print(f'[dimred] {d.V} voxels x {int(d.fit_rows.sum())} fit frames '
              f'(pre {int((d.fit_rows & (d.epoch == 0)).sum())}, post {int((d.fit_rows & (d.epoch == 1)).sum())}); '
              f'smooth {d.smooth_um:g} um, pool {d.pool}, scaling={cfg.scaling}, epoch_weighting={cfg.epoch_weighting}')
    return d


def from_preprocessed(target: str, cfg: Optional[DimRedConfig] = None, load_behavior: bool = True,
                      verbose: bool = True, smooth_um: Optional[float] = None) -> DimRedData:
    """Build DimRedData from a g5ht_preproc output (nd2 path or dataset OUT_DIR)."""
    return from_inputs(load_inputs(target, cfg, load_behavior, verbose), cfg, smooth_um=smooth_um, verbose=verbose)


def _roi_frac(mask_native, b, shape_zhw):
    Z, Hb, Wb = shape_zhw
    m = np.asarray(mask_native, bool)[:, :Hb * b, :Wb * b]
    return m.reshape(Z, Hb, b, Wb, b).mean(axis=(2, 4)).astype(np.float32)


def _qc_traces(pp) -> Dict[str, np.ndarray]:
    """Per-frame preprocessing QC traces used to screen components for artifacts."""
    qc = {}
    for k, nm in (('beh_posture_head_curv', 'head_curv'), ('beh_posture_body_curv', 'body_curv'), ('beh_posture_angvel', 'angvel')):
        try:
            if pp.has(k):
                qc[nm] = np.asarray(getattr(pp, k), float)
        except Exception:  # noqa: BLE001
            pass
    try:
        if pp.has('beh_posture_pc'):
            P = np.asarray(pp.beh_posture_pc, float)
            for i in range(min(4, P.shape[1])):
                qc[f'posture_pc{i + 1}'] = P[:, i]
    except Exception:  # noqa: BLE001
        pass
    for k in ('global_rfp', 'global_gfp', 'missing_frac_t', 'bleach_rfp', 'zncc_patch_mean_t', 'null_region_t'):
        try:
            if pp.has(k):
                v = np.asarray(getattr(pp, k), float)
                if np.isfinite(v).any():
                    qc[k.replace('_t', '') if k.endswith('_mean_t') else k.replace('_region_t', '_region')] = v
        except Exception:  # noqa: BLE001
            pass
    try:
        with np.errstate(all='ignore'):
            qc['zncc_mean'] = np.nanmean(np.asarray(pp.zncc_tz, float), 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        if pp.has('bad_sample_frac_t'):
            qc['bad_sample_frac'] = np.asarray(pp.bad_sample_frac_t, float)
        else:                                                  # older outputs: one full read
            bs = np.asarray(pp.array('bad_sample')[...]) > 0
            qc['bad_sample_frac'] = bs[:, pp.valid_mask].mean(1).astype(float)
            del bs
    except Exception:  # noqa: BLE001
        pass
    return qc


def roi_index(d: DimRedData) -> Dict[str, np.ndarray]:
    """{roi name: bool (V,)} in canonical order (only ROIs present)."""
    out = {}
    if d.roi is None:
        return out
    names = d.roi_names
    for nm in list(ROI_ORDER) + [n for n in names if n not in ROI_ORDER]:
        if nm in names:
            m = d.roi == names.index(nm) + 1
            if m.any():
                out[nm] = m
    return out


def distance_to_boundary_um(d: DimRedData) -> np.ndarray:
    """(V,) distance of each voxel to the tissue boundary in um (edge-artifact screening)."""
    dist = ndimage.distance_transform_edt(np.pad(d.tissue, 1), sampling=d.voxel_um)[1:-1, 1:-1, 1:-1]
    return dist[tuple(d.zyx.T)].astype(np.float32)
