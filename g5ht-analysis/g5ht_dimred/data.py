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

from .constants import EPOCH_CODES, ROI_ORDER, DimRedConfig

_ANALYSIS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, _ANALYSIS_DIR)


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
                'epoch_weighting': self.cfg.epoch_weighting, 'pool': list(self.cfg.pool)}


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


def from_arrays(Y4: np.ndarray, valid: np.ndarray, t_s: np.ndarray, fps: float, frame_ok: np.ndarray,
                encounter_frame: Optional[int], noise_map: np.ndarray, weight_map: np.ndarray,
                cfg: Optional[DimRedConfig] = None, voxel_um=(1.08, 1.08, 1.08), lowpass_hz=None,
                roi_grid: Optional[np.ndarray] = None, roi_names=None, anat=None, qc=None,
                behavior=None, name='dataset', out_dir=None, voxel_qc_maps=None,
                tissue_grid: Optional[np.ndarray] = None) -> DimRedData:
    """Build DimRedData from in-memory arrays (used by from_preprocessed and by tests).

    Args:
        Y4: (T, Z, H, W) signal (dR/R0), NaN = invalid.
        valid: (Z, H, W) voxel validity.
        noise_map: (Z, H, W) per-sample high-frequency noise sigma (dRR0 - dRR0_filtered).
        lowpass_hz: cutoff of the signal's low-pass (None = unfiltered); converts the
            high-frequency noise sigma into the noise remaining in the fitted band.
    """
    cfg = cfg or DimRedConfig()
    from g5ht_preproc.temporal import interpolate_gaps

    T = Y4.shape[0]
    zyx = np.argwhere(valid)
    Y = Y4[:, valid].astype(np.float32)                      # (T, V)
    noise = np.asarray(noise_map)[valid].astype(np.float32)
    wvox = np.asarray(weight_map)[valid].astype(np.float32)
    rows = np.asarray(frame_ok, bool).copy()
    if cfg.window in ('pre', 'post') and encounter_frame is not None:
        ep = np.arange(T) >= encounter_frame
        rows &= ep if cfg.window == 'post' else ~ep
    # voxel coverage on fit rows
    fin = np.isfinite(Y[rows]).mean(0) if rows.any() else np.zeros(Y.shape[1])
    keep = fin >= cfg.min_finite
    Y, zyx, noise, wvox = Y[:, keep], zyx[keep], noise[keep], wvox[keep]
    vqc = {k: np.asarray(m)[valid][keep].astype(np.float32) for k, m in (voxel_qc_maps or {}).items()}
    roi_v = roi_grid[tuple(zyx.T)] if roi_grid is not None else None
    grid = tuple(valid.shape)
    vox = np.asarray(voxel_um, float)

    # ---- optional pooling (weighted by preprocessing noise weights)
    if tuple(cfg.pool) != (1, 1, 1):
        wts = np.where(np.isfinite(wvox) & (wvox > 0), wvox, 1.0)
        P, uniq, inv = _pool_matrix(zyx, cfg.pool, wts)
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
        pz, py, px = cfg.pool
        grid = (int(np.ceil(grid[0] / pz)), int(np.ceil(grid[1] / py)), int(np.ceil(grid[2] / px)))
        vox = vox * np.array(cfg.pool, float)
        if anat is not None:
            anat = _block_mean(anat, cfg.pool)

    # ---- fill short NaN gaps within fit rows (filtered data has few); drop rows outside fit set
    Yf = Y[rows]
    Yfill, filled = interpolate_gaps(Yf, None)
    still = ~np.isfinite(Yfill)
    if still.any():                                          # edges: column means
        colmean = np.nanmean(Yfill, 0)
        Yfill[still] = np.take(colmean, np.nonzero(still)[1])
    Yout = np.full(Y.shape, np.nan, np.float32)
    Yout[rows] = Yfill
    filled_full = np.zeros(Y.shape, bool)
    filled_full[rows] = filled | still

    # ---- noise in the fitted band
    if lowpass_hz is not None:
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
        scale = np.ones(Y.shape[1], np.float32)
    else:
        raise ValueError(f'unknown scaling {cfg.scaling!r}')
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
    center = np.nanmean(Yout[rows] / scale, 0).astype(np.float32)

    # ---- epochs
    epoch = np.ones(T, np.int8)
    if encounter_frame is not None:
        epoch[:encounter_frame] = EPOCH_CODES['pre']
        if cfg.guard_s > 0:
            g = int(round(cfg.guard_s * fps))
            epoch[max(0, encounter_frame - g):encounter_frame + g] = EPOCH_CODES['transition']

    # ---- tissue grid (for edge distances): the preprocessing tissue mask when given (the valid-voxel
    # mask can be fragmented, which would make every voxel look like an edge voxel), else kept voxels
    if tissue_grid is not None and tuple(cfg.pool) == (1, 1, 1):
        tissue = np.asarray(tissue_grid, bool) | np.zeros(grid, bool)
    else:
        tissue = np.zeros(grid, bool)
    tissue[tuple(zyx.T)] = True
    half = checkerboard_halves(zyx, cfg.split_block, cfg.split_guard)

    d = DimRedData(Y=Yout, fit_rows=rows, scale=scale, center=center, epoch=epoch, t_s=np.asarray(t_s, float),
                   fps=float(fps), encounter_frame=encounter_frame, zyx=zyx.astype(np.int32), grid_shape=grid,
                   voxel_um=vox, noise_sigma=noise_fit.astype(np.float32), weight=wvox.astype(np.float32), cfg=cfg,
                   roi=roi_v, roi_names=list(roi_names or []), anat=anat, tissue=tissue, filled=filled_full,
                   qc=qc or {}, behavior=behavior or {}, name=name, out_dir=out_dir,
                   spatial_half=half.astype(np.int8), voxel_qc=vqc)
    _assign_blocks(d)
    d._init_epoch_var()
    return d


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
    starts = [0] + ([d.encounter_frame] if d.encounter_frame else []) + [T]
    for s, e in zip(starts[:-1], starts[1:]):
        for b0 in range(s, e, blen):
            b1 = min(b0 + blen, e)
            block[b0:b1] = b
            test_ok[b0 + gap:max(b0 + gap, b1 - gap)] = True
            b += 1
    block[~d.fit_rows] = -1
    d.time_block = block
    d.test_ok = test_ok & d.fit_rows


def from_preprocessed(target: str, cfg: Optional[DimRedConfig] = None, load_behavior: bool = True,
                      verbose: bool = True) -> DimRedData:
    """Build DimRedData from a g5ht_preproc output (nd2 path or dataset OUT_DIR)."""
    cfg = cfg or DimRedConfig()
    import g5ht_preproc  # noqa: F401
    from g5ht_preproc import io as pio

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
        from behavior.analysis import load_roi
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
        from g5ht_preproc.context import behavior_signals, load_behavior_safe
        bo = load_behavior_safe(out_dir, verbose=False)
        if bo is not None:
            beh = {k: v for k, v in behavior_signals(bo, len(pp.t_s)).items() if v is not None}
            vel = getattr(bo, 'velocity_confocal', None)
            if vel is not None:
                v = np.asarray(vel, float).ravel()[:len(pp.t_s)]
                beh['velocity'] = np.concatenate([v, np.full(len(pp.t_s) - len(v), np.nan)])

    d = from_arrays(Y4, valid, pp.t_s, pp.fps, pp.frame_ok, pp.encounter_frame, pp.noise_map, pp.weight,
                    cfg=cfg, voxel_um=tuple(pp.meta.get('voxel_size_um_zyx') or (1.08, 1.08, 1.08)),
                    lowpass_hz=lp, roi_grid=roi_grid, roi_names=roi_names, anat=pp.rfp_ref, qc=qc,
                    behavior=beh, name=os.path.basename(out_dir.rstrip('/')), out_dir=out_dir,
                    voxel_qc_maps={k: getattr(pp, k) for k in ('rfp_excess', 'bad_sample_frac') if pp.has(k)},
                    tissue_grid=(pp.tissue_frac >= params.get('min_tissue_frac', 0.5)) if pp.has('tissue_frac') else None)
    log(f'[dimred] {d.V} voxels x {int(d.fit_rows.sum())} fit frames '
        f'(pre {int((d.fit_rows & (d.epoch == 0)).sum())}, post {int((d.fit_rows & (d.epoch == 1)).sum())}); '
        f'scaling={cfg.scaling}, epoch_weighting={cfg.epoch_weighting}')
    return d


def _roi_frac(mask_native, b, shape_zhw):
    Z, Hb, Wb = shape_zhw
    m = np.asarray(mask_native, bool)[:, :Hb * b, :Wb * b]
    return m.reshape(Z, Hb, b, Wb, b).mean(axis=(2, 4)).astype(np.float32)


def _qc_traces(pp) -> Dict[str, np.ndarray]:
    """Per-frame preprocessing QC traces used to screen components for artifacts."""
    qc = {}
    for k in ('global_rfp', 'global_gfp', 'missing_frac_t', 'bleach_rfp'):
        try:
            qc[k] = np.asarray(getattr(pp, k), float)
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
            bs = np.asarray(pp.array('bad_sample')[...])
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
