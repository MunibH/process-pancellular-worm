"""Decompositions with one interface: fit_pca, fit_ica, fit_nmf, fit_parcels, fit_dmd, fit_cpca,
global_component (+ remove_global for residual decompositions).

Every method returns a :class:`Decomposition`::

    spatial_scaled (k, V)  maps in fitting (scaled) units, real or complex
    temporal       (T, k)  time courses on the full timeline (NaN where a frame was not fitted)
    ve_solo        (k,)    fraction of (unweighted, globally centered) variance each component
                           explains on its own
    ve_total       float   variance explained by all components together
    ve_epoch       {epoch: {'solo': (k,), 'total': float}} on epoch-centered data
    extras, params

``dec.spatial(d)`` gives the maps in dR/R0 units and ``dec.volume(d, i)`` a (Z, H, W) volume.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from scipy import sparse
from scipy.signal import butter, hilbert, sosfiltfilt
from sklearn.utils.extmath import randomized_svd

from .constants import EPOCHS
from .data import DimRedData


# ======================================================================== container
@dataclass
class Decomposition:
    method: str
    spatial_scaled: np.ndarray
    temporal: np.ndarray
    ve_solo: np.ndarray
    ve_total: float
    ve_epoch: Dict[str, dict] = field(default_factory=dict)
    extras: Dict[str, object] = field(default_factory=dict)
    params: Dict[str, object] = field(default_factory=dict)
    labels: list = field(default_factory=list)

    @property
    def k(self):
        return self.spatial_scaled.shape[0]

    @property
    def is_complex(self):
        return np.iscomplexobj(self.spatial_scaled)

    def spatial(self, d: DimRedData) -> np.ndarray:
        """(k, V) maps in dR/R0 units (per unit of the time course)."""
        return self.spatial_scaled * d.scale[None]

    def volume(self, d: DimRedData, i: int, part: str = 'real') -> np.ndarray:
        s = self.spatial(d)[i]
        s = {'real': np.real(s), 'abs': np.abs(s), 'angle': np.angle(s), 'imag': np.imag(s)}[part]
        return d.to_volume(s.astype(np.float32))

    def corr_maps(self, d: DimRedData, comps=None, rows=None) -> np.ndarray:
        """(k, V) Pearson correlation of every voxel's time course with each component time course
        (|c| for complex) over fit rows: a scale-free, noise-robust view of where a component lives."""
        comps = list(range(self.k)) if comps is None else list(comps)
        rows = d.fit_rows if rows is None else rows
        idx = np.flatnonzero(rows)
        TC = self.temporal[idx][:, comps]
        TC = np.abs(TC) if np.iscomplexobj(TC) else TC
        TC = (TC - TC.mean(0)) / np.maximum(TC.std(0), 1e-12)
        num = np.zeros((len(comps), d.V))
        ss = np.zeros(d.V)
        mu = np.zeros(d.V)
        for i0 in range(0, len(idx), 256):
            X = d.Y[idx[i0:i0 + 256]].astype(np.float64)
            mu += X.sum(0)
        mu /= len(idx)
        for i0 in range(0, len(idx), 256):
            X = d.Y[idx[i0:i0 + 256]].astype(np.float64) - mu
            num += TC[i0:i0 + 256].T @ X
            ss += (X ** 2).sum(0)
        return (num / np.sqrt(np.maximum(ss, 1e-24)) / np.sqrt(len(idx))).astype(np.float32)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = {'spatial_scaled': self.spatial_scaled, 'temporal': self.temporal, 've_solo': self.ve_solo}
        meta = {'method': self.method, 've_total': self.ve_total, 'params': self.params, 'labels': self.labels,
                've_epoch': {e: {'solo': np.asarray(v['solo']).tolist(), 'total': v['total']}
                             for e, v in self.ve_epoch.items()}, 'extras': {}}
        for k, v in self.extras.items():
            if isinstance(v, np.ndarray):
                arrays['x_' + k] = v
            else:
                meta['extras'][k] = v
        np.savez_compressed(path, **arrays)
        with open(path.replace('.npz', '') + '.json', 'w') as f:
            json.dump(_json_safe(meta), f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> 'Decomposition':
        z = np.load(path, allow_pickle=False)
        with open(path.replace('.npz', '') + '.json') as f:
            meta = json.load(f)
        extras = dict(meta.get('extras', {}))
        extras.update({k[2:]: z[k] for k in z.files if k.startswith('x_')})
        ve_epoch = {e: {'solo': np.asarray(v['solo']), 'total': v['total']} for e, v in meta['ve_epoch'].items()}
        return cls(method=meta['method'], spatial_scaled=z['spatial_scaled'], temporal=z['temporal'],
                   ve_solo=z['ve_solo'], ve_total=meta['ve_total'], ve_epoch=ve_epoch, extras=extras,
                   params=meta.get('params', {}), labels=meta.get('labels', []))

    def summary(self) -> dict:
        out = {'method': self.method, 'k': self.k, 've_total': self.ve_total,
               've_epoch_total': {e: v['total'] for e, v in self.ve_epoch.items()}}
        for key in ('stability', 'split_half_r'):
            if key in self.extras:
                out[key] = np.asarray(self.extras[key]).tolist()
        return out


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


# ======================================================================== shared helpers
def _real_basis(S: np.ndarray) -> np.ndarray:
    """Orthonormal (V, q) basis of the real row space of S (complex rows -> Re and Im)."""
    R = np.vstack([S.real, S.imag]) if np.iscomplexobj(S) else S
    R = R[np.linalg.norm(R, axis=1) > 1e-12]
    Q, _ = np.linalg.qr(R.T.astype(np.float64))
    return Q.astype(np.float32)


def explained_variance(d: DimRedData, S: np.ndarray, rows=None, center: str = 'global', chunk: int = 256):
    """Solo and joint variance explained by maps S (k, V) on (unweighted) scaled data.

    Returns:
        (solo (k,), total float)
    """
    rows = d.fit_rows if rows is None else rows
    idx = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
    if idx.size == 0:
        return np.full(S.shape[0], np.nan), np.nan
    Q = _real_basis(S)
    solo_bases = [_real_basis(S[i:i + 1]) for i in range(S.shape[0])]
    tot = 0.0
    proj = 0.0
    solo = np.zeros(S.shape[0])
    X_all = d.scaled(idx, center=center)
    for i0 in range(0, len(idx), chunk):
        X = X_all[i0:i0 + chunk]
        tot += float((X ** 2).sum())
        proj += float(((X @ Q) ** 2).sum())
        for i, B in enumerate(solo_bases):
            solo[i] += float(((X @ B) ** 2).sum())
    return solo / max(tot, 1e-12), proj / max(tot, 1e-12)


def project(d: DimRedData, S: np.ndarray, rows=None) -> np.ndarray:
    """Least-squares time courses of maps S (k, V) for every fit row; NaN elsewhere -> (T, k)."""
    rows = d.fit_rows if rows is None else rows
    idx = np.flatnonzero(rows)
    pinv = np.linalg.pinv(S.astype(np.complex128 if np.iscomplexobj(S) else np.float64))   # (V, k)
    out = np.full((d.T, S.shape[0]), np.nan, dtype=np.complex64 if np.iscomplexobj(S) else np.float32)
    for i0 in range(0, len(idx), 512):
        r = idx[i0:i0 + 512]
        out[r] = d.scaled(r) @ pinv
    return out


def _finish(d: DimRedData, method: str, S: np.ndarray, temporal: Optional[np.ndarray] = None,
            extras=None, params=None, order=True, sign='sum') -> Decomposition:
    """Common tail: sign convention, time courses, variance explained, ordering."""
    S = np.asarray(S)
    if not np.iscomplexobj(S) and sign:
        maps = S * d.scale[None]
        if sign == 'skew':
            m3 = ((maps - maps.mean(1, keepdims=True)) ** 3).mean(1)
            sgn = np.sign(m3)
        else:
            sgn = np.sign(maps.sum(1))
        sgn[sgn == 0] = 1
        S = S * sgn[:, None]
        if temporal is not None:
            temporal = temporal * sgn[None]
    if temporal is None:
        temporal = project(d, S)
    solo, total = explained_variance(d, S)
    ve_epoch = {}
    for e in EPOCHS:
        r = d.epoch_rows(e)
        if r.sum() > 2:
            s_e, t_e = explained_variance(d, S, rows=r, center='epoch')
            ve_epoch[e] = {'solo': s_e, 'total': t_e}
    extras = extras or {}
    if order:
        o = np.argsort(-solo)
        S, temporal, solo = S[o], temporal[:, o], solo[o]
        for e in ve_epoch:
            ve_epoch[e]['solo'] = ve_epoch[e]['solo'][o]
        for key, v in list(extras.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(o) and key.startswith('per_'):
                extras[key] = v[o]
    return Decomposition(method=method, spatial_scaled=S.astype(np.complex64 if np.iscomplexobj(S) else np.float32),
                         temporal=temporal, ve_solo=solo, ve_total=total, ve_epoch=ve_epoch,
                         extras=extras, params=params or {})


# ======================================================================== PCA
def fit_pca(d: DimRedData, k: int, weighting: Optional[str] = None, rows=None, seed: int = 0,
            epoch_ranks: Optional[Dict[str, int]] = None) -> Decomposition:
    """Noise-weighted PCA via randomized SVD.

    weighting:
        'none' | 'equal_samples' | 'equal_variance'  row-weighted joint PCA (see DimRedData), or
        'union'  union of per-epoch subspaces: PCA of each epoch alone (epoch-centered, rank
                 ``epoch_ranks[epoch]``, e.g. its SVCA reliable rank) + the encounter-step direction,
                 orthonormalized and then rotated to joint principal axes. Each epoch's reliable
                 structure is contained by construction, so the small pre-encounter dynamics never
                 compete with the large post-encounter variance for components.

    ``extras['eig_frac']`` are eigenvalue fractions of the (weighted) fitting matrix.
    """
    weighting = weighting or d.cfg.epoch_weighting
    if weighting == 'union':
        return _fit_pca_union(d, k, rows, seed, epoch_ranks)
    M, idx, w = d.design(rows, weighting)
    k = int(min(k, min(M.shape) - 1))
    U, s, Vt = randomized_svd(M, k, n_iter=6, random_state=seed)
    tot = float((M.astype(np.float64) ** 2).sum())
    dec = _finish(d, 'pca', Vt, order=False,
                  extras={'eig_frac': (s ** 2 / tot).astype(np.float64), 'sv': s, 'total_var_w': tot},
                  params={'k': k, 'weighting': weighting})
    dec.labels = [f'PC{i + 1}' for i in range(dec.k)]
    return dec


def _fit_pca_union(d: DimRedData, k: int, rows=None, seed: int = 0, epoch_ranks=None) -> Decomposition:
    base = d.fit_rows if rows is None else rows
    base_idx = np.flatnonzero(base) if np.asarray(base).dtype == bool else np.asarray(base)
    ep = d.epoch[base_idx]
    epoch_ranks = epoch_ranks or d.epoch_ranks or {e: k for e in EPOCHS}
    blocks = []
    for e, code in (('pre', 0), ('post', 1)):
        r_idx = base_idx[ep == code]
        ke = int(min(epoch_ranks.get(e, 0), max(len(r_idx) - 2, 0)))
        if ke <= 0:
            continue
        X = d.scaled(r_idx, center='rows')
        _, _, Vt = randomized_svd(X, ke, n_iter=6, random_state=seed)
        blocks.append(Vt)
    pre_i, post_i = base_idx[ep == 0], base_idx[ep == 1]
    if len(pre_i) and len(post_i):                         # encounter step direction
        step = d.scaled(post_i).mean(0) - d.scaled(pre_i).mean(0)
        blocks.append((step / max(np.linalg.norm(step), 1e-12))[None])
    B = np.vstack(blocks).astype(np.float64)
    _, sb, Vb = np.linalg.svd(B, full_matrices=False)
    Q = Vb[sb > 0.3]                                       # drop near-duplicate (shared) directions
    # rotate to joint principal axes (unweighted variance) within the union subspace
    X = d.scaled(base_idx)
    C = (X @ Q.T).astype(np.float64)
    _, s, Rt = np.linalg.svd(C, full_matrices=False)
    Vt = (Rt @ Q).astype(np.float32)
    kk = int(min(k, Vt.shape[0])) if k else Vt.shape[0]
    tot = float((X.astype(np.float64) ** 2).sum())
    dec = _finish(d, 'pca', Vt[:kk], order=False,
                  extras={'eig_frac': (s[:kk] ** 2 / tot), 'sv': s[:kk], 'total_var_w': tot,
                          'union_dim': int(Vt.shape[0])},
                  params={'k': kk, 'weighting': 'union', 'epoch_ranks': dict(epoch_ranks)})
    dec.labels = [f'PC{i + 1}' for i in range(dec.k)]
    return dec


# ======================================================================== spatial ICA
def fit_ica(d: DimRedData, k: int, pca: Optional[Decomposition] = None, restarts: int = 10,
            seed: int = 0) -> Decomposition:
    """Spatial ICA in the top-k PCA subspace (maps independent over voxels -> localized sources).

    ``extras['stability']`` (k,): median best-match |r| of each map across ``restarts`` runs
    (ICASSO-style; < ~0.8 means the component is not uniquely determined).
    """
    from sklearn.decomposition import FastICA
    if pca is None or pca.k < k:
        pca = fit_pca(d, k, seed=seed)
    B = pca.spatial_scaled[:k].T.astype(np.float64)              # (V, k) orthonormal columns
    runs = []
    for r in range(max(1, restarts)):
        ica = FastICA(n_components=k, whiten='unit-variance', max_iter=2000, tol=1e-5,
                      random_state=seed + r)
        Smap = ica.fit_transform(B).T                            # (k, V) independent spatial maps
        Smap /= np.linalg.norm(Smap, axis=1, keepdims=True)
        runs.append(Smap)
    ref = runs[0]
    stab = np.ones(k)
    if len(runs) > 1:
        from .validation import match_components
        ms = []
        for other in runs[1:]:
            _, r_abs = match_components(ref, other)
            ms.append(r_abs)
        stab = np.median(np.stack(ms), 0)
    dec = _finish(d, 'ica', ref.astype(np.float32), sign='skew',
                  extras={'per_stability': stab}, params={'k': k, 'restarts': restarts})
    dec.extras['stability'] = dec.extras.pop('per_stability')
    dec.labels = [f'IC{i + 1}' for i in range(dec.k)]
    return dec


# ======================================================================== NMF
def _rows_mask(d: DimRedData, rows) -> np.ndarray:
    """bool (T,) from a bool mask or an index array (bootstrap passes repeated indices)."""
    if rows is None:
        return d.fit_rows
    rows = np.asarray(rows)
    if rows.dtype == bool:
        return rows & d.fit_rows
    m = np.zeros(d.T, bool)
    m[rows] = True
    return m & d.fit_rows


def fit_nmf(d: DimRedData, k: int, rows=None, restarts: int = 3, seed: int = 0, floor_pct: float = 5.0,
            max_iter: int = 500) -> Decomposition:
    """Non-negative matrix factorisation of the dR/R0 signal above its per-voxel floor.

    ``X = clip(Y - q_floor, 0)`` in dR/R0 units (q_floor: per-voxel ``floor_pct`` percentile over the
    fit rows), so both the spatial maps (unit-norm, >= 0: ROI-like) and the time courses (>= 0:
    concentration-like) are directly interpretable. Several restarts; the reference is the run with
    the lowest reconstruction error, ``extras['stability']`` the median matched |r| of its maps
    across the other runs. Time courses outside the fit rows are NaN.
    """
    from sklearn.decomposition import NMF
    from .validation import match_components
    rows_b = _rows_mask(d, rows)
    idx = np.flatnonzero(rows_b)
    if isinstance(rows, np.ndarray) and rows.dtype != bool:       # bootstrap: repeated rows
        idx = np.asarray(rows, int)
    X = d.Y[idx].astype(np.float32)
    floor = np.nanpercentile(d.Y[d.fit_rows], floor_pct, axis=0).astype(np.float32)
    floor = np.where(np.isfinite(floor), floor, 0.0)
    X = np.clip(np.nan_to_num(X - floor[None], nan=0.0), 0, None)
    k = int(min(k, X.shape[0] - 1, X.shape[1] - 1))
    runs = []
    for r in range(max(1, restarts)):
        nmf = NMF(n_components=k, init='nndsvda' if r == 0 else 'random', max_iter=max_iter, tol=1e-4,
                  random_state=seed + r)
        W = nmf.fit_transform(X)                                   # (n, k) >= 0
        H = nmf.components_.astype(np.float32)                     # (k, V) >= 0
        nrm = np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
        runs.append((float(nmf.reconstruction_err_), H / nrm, W * nrm.T))
    runs.sort(key=lambda r: r[0])
    err, H, W = runs[0]
    stab = np.ones(k)
    if len(runs) > 1:
        ms = [match_components(H, other[1])[1] for other in runs[1:]]
        stab = np.median(np.stack(ms), 0)
    tc = np.full((d.T, k), np.nan, np.float32)
    tc[idx] = W.astype(np.float32)
    dec = _finish(d, 'nmf', (H / d.scale[None]).astype(np.float32), temporal=tc, sign=None,
                  extras={'per_stability': stab, 'floor_dRR0': floor, 'recon_err': err},
                  params={'k': k, 'restarts': restarts, 'floor_pct': floor_pct})
    dec.extras['stability'] = dec.extras.pop('per_stability')
    dec.labels = [f'NMF{i + 1}' for i in range(dec.k)]
    return dec


# ======================================================================== global signal / residual
def global_component(d: DimRedData, rows=None) -> Decomposition:
    """The population signal as a one-component decomposition.

    Time course = inverse-noise-weighted mean dR/R0 over voxels (``extras['trace_dRR0']``, raw);
    map = per-voxel regression coefficient on the centred trace (scaled units), so that
    ``temporal @ spatial_scaled`` is the rank-1 'global' model of the scaled data.
    """
    rows_b = _rows_mask(d, rows)
    idx = np.flatnonzero(rows_b)
    w = np.where(np.isfinite(d.weight) & (d.weight > 0), d.weight, 0.0).astype(np.float64)
    Y = np.nan_to_num(d.Y[idx]).astype(np.float64)
    g = (Y @ w) / max(w.sum(), 1e-12)
    gc = g - g.mean()
    X = d.scaled(idx).astype(np.float64)
    beta = (gc @ X) / max(float(gc @ gc), 1e-12)
    tc = np.full((d.T, 1), np.nan, np.float32)
    tc[idx, 0] = gc.astype(np.float32)
    trace = np.full(d.T, np.nan, np.float32)
    trace[idx] = g.astype(np.float32)
    dec = _finish(d, 'global', beta[None].astype(np.float32), temporal=tc, sign=None, order=False,
                  extras={'trace_dRR0': trace, 'mean_dRR0': float(g.mean())}, params={'k': 1})
    dec.labels = ['global']
    return dec


def remove_global(d: DimRedData, glob: Decomposition, window: Optional[str] = None) -> DimRedData:
    """Data with the rank-1 global model regressed out of every voxel (dR/R0 units); the scale is
    kept so residual maps stay comparable with the full-data maps."""
    from .data import restrict_rows
    e = restrict_rows(d, d.fit_rows, window=window or d.window)
    idx = np.flatnonzero(e.fit_rows)
    gc = np.nan_to_num(glob.temporal[idx, 0]).astype(np.float32)
    beta_dRR0 = (glob.spatial_scaled[0] * d.scale).astype(np.float32)
    e.Y[idx] = e.Y[idx] - gc[:, None] * beta_dRR0[None]
    e.center = np.nanmean(e.Y[idx] / e.scale, 0).astype(np.float32)
    e._init_epoch_var()
    return e


# ======================================================================== parcellation
def grid_connectivity(d: DimRedData) -> sparse.csr_matrix:
    """6-neighbour adjacency between kept voxels on the data grid."""
    lut = np.full(d.grid_shape, -1, np.int64)
    lut[tuple(d.zyx.T)] = np.arange(d.V)
    rows, cols = [], []
    for ax in range(3):
        sh = [0, 0, 0]
        sh[ax] = 1
        nb = d.zyx + np.array(sh)
        ok = nb[:, ax] < d.grid_shape[ax]
        j = np.full(d.V, -1)
        j[ok] = lut[tuple(nb[ok].T)]
        m = j >= 0
        rows.append(np.flatnonzero(m))
        cols.append(j[m])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    A = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(d.V, d.V))
    return (A + A.T).tocsr()


def ward_labels(d: DimRedData, embedding: np.ndarray, ks, cache_dir: Optional[str] = None) -> Dict[int, np.ndarray]:
    """Connectivity-constrained Ward clustering, cut at several K (tree computed once; the joblib
    cache lives in a temporary directory that is removed afterwards)."""
    from joblib import Memory
    from sklearn.cluster import AgglomerativeClustering
    conn = grid_connectivity(d)
    out = {}
    with tempfile.TemporaryDirectory(prefix='g5ht_ward_') as tmp:
        mem = Memory(cache_dir or tmp, verbose=0)
        for K in sorted(set(int(k) for k in ks)):
            K = min(K, d.V - 1)
            ac = AgglomerativeClustering(n_clusters=K, linkage='ward', connectivity=conn,
                                         compute_full_tree=True, memory=mem)
            out[K] = ac.fit_predict(embedding).astype(np.int32)
    return out


def parcel_maps(labels: np.ndarray, K: int, weight: Optional[np.ndarray] = None) -> np.ndarray:
    """(K, V) averaging maps (rows sum to 1; inverse-noise weighted when ``weight`` given)."""
    w = np.ones(len(labels)) if weight is None else np.where(np.isfinite(weight) & (weight > 0), weight, 0)
    S = np.zeros((K, len(labels)), np.float32)
    S[labels, np.arange(len(labels))] = w
    S /= np.maximum(S.sum(1, keepdims=True), 1e-12)
    return S


def fit_parcels(d: DimRedData, n_parcels: int, pca: Decomposition, labels: Optional[np.ndarray] = None,
                embed_k: Optional[int] = None) -> Decomposition:
    """Spatially contiguous parcels (Ward on the PCA-denoised voxel embedding). K is chosen by
    ``validation.parcel_k_sweep`` (split-half reproducibility, then held-out LOO prediction).

    Time courses are inverse-noise-weighted parcel means; ``extras['traces_dRR0']`` (T, K) holds
    them in dR/R0 units, ``extras['labels']`` (V,) the parcel of every voxel.
    """
    if labels is None:
        kk = embed_k or pca.k
        emb = (pca.spatial_scaled[:kk].T * pca.extras.get('sv', np.ones(kk))[:kk][None]).astype(np.float32)
        labels = ward_labels(d, emb, [n_parcels])[min(n_parcels, d.V - 1)]
    K = int(labels.max()) + 1
    W = parcel_maps(labels, K, d.weight)
    traces = np.full((d.T, K), np.nan, np.float32)
    r = d.fit_rows
    Yr = np.where(np.isfinite(d.Y[r]), d.Y[r], 0)
    traces[r] = Yr @ W.T
    # maps for projection/variance: indicator rows (LS projection = scaled parcel mean)
    S = parcel_maps(labels, K)
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    cent = np.zeros((K, 3))
    for i in range(K):
        cent[i] = d.coords_um[labels == i].mean(0)
    dec = _finish(d, 'parcels', S, sign=None, order=False,
                  extras={'labels': labels, 'traces_dRR0': traces, 'centroid_um': cent,
                          'size': np.bincount(labels, minlength=K)},
                  params={'n_parcels': K})
    # order parcels anterior -> posterior for readability
    o = np.argsort(cent[:, 2])
    remap = np.empty(K, np.int32)
    remap[o] = np.arange(K)
    dec.spatial_scaled = dec.spatial_scaled[o]
    dec.temporal = dec.temporal[:, o]
    dec.ve_solo = dec.ve_solo[o]
    for e in dec.ve_epoch:
        dec.ve_epoch[e]['solo'] = dec.ve_epoch[e]['solo'][o]
    dec.extras.update(labels=remap[labels], traces_dRR0=traces[:, o], centroid_um=cent[o],
                      size=dec.extras['size'][o])
    dec.labels = [f'P{i + 1}' for i in range(K)]
    return dec


# ======================================================================== DMD
def _delay_embed(Z: np.ndarray, ok: np.ndarray, delays: int):
    """Stack [z(t), z(t-1), ..., z(t-d+1)] for t where the window and t+1 are all good.

    Returns:
        X0 (rd, m), X1 (rd, m), t index of each X0 column
    """
    T, r = Z.shape
    good = np.asarray(ok, bool)
    ts = []
    for t in range(delays - 1, T - 1):
        if good[t - delays + 1:t + 2].all():
            ts.append(t)
    ts = np.asarray(ts, int)
    if ts.size == 0:
        return np.zeros((r * delays, 0)), np.zeros((r * delays, 0)), ts

    def stack(tt):
        return np.concatenate([Z[tt - j] for j in range(delays)], axis=1).T     # (rd, m)

    return stack(ts), stack(ts + 1), ts


def dmd_core(X0: np.ndarray, X1: np.ndarray, rank: Optional[int] = None, tls: bool = True):
    """(TLS-)exact DMD. Returns eigenvalues (q,), modes (n, q), reduced operator (n x n)."""
    n = X0.shape[0]
    q = min(rank or n, n, X0.shape[1])
    if tls:
        Zs = np.vstack([X0, X1])
        _, _, Vh = np.linalg.svd(Zs, full_matrices=False)
        Vq = Vh[:q].conj().T
        P = Vq @ Vq.conj().T
        X0, X1 = X0 @ P, X1 @ P
    U, s, Vh = np.linalg.svd(X0, full_matrices=False)
    U, s, Vh = U[:, :q], s[:q], Vh[:q]
    Atil = U.conj().T @ X1 @ Vh.conj().T / s[None]
    lam, W = np.linalg.eig(Atil)
    Phi = X1 @ Vh.conj().T / s[None] @ W
    A = U @ Atil @ U.conj().T
    return lam, Phi, A


def fit_dmd(d: DimRedData, pca: Decomposition, rank: Optional[int] = None, delays: int = 1, tls: bool = True,
            epoch: Optional[str] = None, n_boot: int = 0, seed: int = 0) -> Decomposition:
    """DMD in the top-``rank`` PCA subspace (optionally time-delay embedded and per epoch).

    extras:
        lam (q,) discrete eigenvalues; freq_hz, tau_s (decay time; inf = persistent; <0 growing);
        amplitude (q,) rms mode activity; boot_lam (n_boot, q) matched bootstrap eigenvalues.
    Only one mode of each complex-conjugate pair is kept (freq >= 0).
    """
    r = int(min(rank or min(pca.k, 20), pca.k))
    Z = pca.temporal[:, :r].astype(np.float64)
    ok = d.epoch_rows(epoch) & np.isfinite(Z).all(1)
    if epoch is not None:                       # per-epoch dynamics: remove the epoch's mean state
        Z = Z - np.nanmean(Z[ok], 0, keepdims=True)
    X0, X1, ts = _delay_embed(np.nan_to_num(Z), ok, delays)
    if X0.shape[1] < 3 * r * delays:
        raise ValueError(f'too few consecutive frames for DMD (pairs={X0.shape[1]}, rank*delays={r * delays})')
    lam, Phi, A = dmd_core(X0, X1, None, tls)
    dt = 1.0 / d.fps
    # mode activity: least-squares projection of every delay vector
    Zf = np.nan_to_num(Z)
    allok = np.isfinite(Z).all(1) & d.fit_rows
    Xall = np.full((d.T, r * delays), np.nan)
    for t in range(delays - 1, d.T):
        if allok[t - delays + 1:t + 1].all():
            Xall[t] = np.concatenate([Zf[t - j] for j in range(delays)])
    act = np.full((d.T, len(lam)), np.nan + 0j, np.complex64)
    good = np.isfinite(Xall).all(1)
    act[good] = (np.linalg.pinv(Phi) @ Xall[good].T).T
    amp = np.sqrt(np.nanmean(np.abs(act[good & d.epoch_rows(epoch)]) ** 2, 0)) * np.linalg.norm(Phi, axis=0)
    keep = np.imag(lam) >= -1e-9
    lam, Phi, act, amp = lam[keep], Phi[:, keep], act[:, keep], amp[keep]
    om = np.log(lam.astype(np.complex128)) / dt
    o = np.argsort(-amp)
    lam, Phi, act, amp, om = lam[o], Phi[:, o], act[:, o], amp[o], om[o]
    spatial = (Phi[:r].T @ pca.spatial_scaled[:r].astype(np.complex128))     # (q, V) current-time block
    freq = om.imag / (2 * np.pi)
    with np.errstate(divide='ignore'):
        tau = np.where(np.abs(om.real) > 1e-12, -1.0 / om.real, np.inf)
    extras = {'lam': lam, 'freq_hz': freq, 'tau_s': tau, 'amplitude': amp, 'n_pairs': int(X0.shape[1]),
              'A_reduced': A, 'fps': float(d.fps)}
    if n_boot:
        extras['boot_lam'] = _dmd_bootstrap(d, X0, X1, ts, lam, tls, n_boot, seed)
    dec = _finish(d, 'dmd', spatial.astype(np.complex64), temporal=act, extras=extras, order=False, sign=None,
                  params={'rank': r, 'delays': delays, 'tls': tls, 'epoch': epoch or 'all'})
    dec.labels = [f'DMD{i + 1} {f:.3f}Hz' for i, f in enumerate(freq)]
    return dec


def _dmd_bootstrap(d, X0, X1, ts, lam_ref, tls, n_boot, seed):
    """Block bootstrap over time blocks of the snapshot pairs; eigenvalues matched to the reference."""
    from scipy.optimize import linear_sum_assignment
    rng = np.random.default_rng(seed)
    blocks = d.time_block[ts]
    ub = np.unique(blocks)
    out = np.full((n_boot, len(lam_ref)), np.nan + 0j)
    for b in range(n_boot):
        pick = rng.choice(ub, len(ub), replace=True)
        cols = np.concatenate([np.flatnonzero(blocks == u) for u in pick])
        try:
            lam_b, _, _ = dmd_core(X0[:, cols], X1[:, cols], None, tls)
        except np.linalg.LinAlgError:
            continue
        lam_b = lam_b[np.imag(lam_b) >= -1e-9]
        C = np.abs(np.log(lam_ref[:, None].astype(complex)) - np.log(lam_b[None].astype(complex)))
        i, j = linear_sum_assignment(C)
        out[b, i] = lam_b[j]
    return out


# ======================================================================== complex (Hilbert) PCA
def fit_cpca(d: DimRedData, pca: Decomposition, k: int = 6, band=(0.01, 0.25), rank: Optional[int] = None,
             edge_s: float = 10.0) -> Decomposition:
    """Complex PCA of the band-limited analytic signal within the PCA subspace.

    Each mode has an amplitude map |s| (where) and a phase map angle(s) (when): voxels with a more
    positive phase reach their peak earlier, by phase/(2 pi f) seconds. Time courses are complex
    (|c| = mode envelope, angle(c) = mode phase).
    """
    from g5ht_processing.preproc.temporal import interpolate_gaps
    r = int(min(rank or pca.k, pca.k))
    Z, _ = interpolate_gaps(pca.temporal[:, :r].astype(np.float32), None)
    for j in range(r):                                         # hold edges
        col = Z[:, j]
        fin = np.flatnonzero(np.isfinite(col))
        if fin.size:
            col[:fin[0]] = col[fin[0]]
            col[fin[-1] + 1:] = col[fin[-1]]
    Z = np.nan_to_num(Z).astype(np.float64)
    nyq = d.fps / 2
    lo, hi = band
    if lo and lo > 0:
        sos = butter(3, [lo / nyq, min(hi / nyq, 0.99)], btype='band', output='sos')
    else:
        sos = butter(3, min(hi / nyq, 0.99), btype='low', output='sos')
    Zb = sosfiltfilt(sos, Z, axis=0)
    Za = hilbert(Zb, axis=0)
    edge = int(round(edge_s * d.fps))
    use = d.fit_rows.copy()
    use[:edge] = False
    use[-edge:] = False
    C = Za[use].conj().T @ Za[use] / use.sum()
    ev, E = np.linalg.eigh(C)
    o = np.argsort(-ev)
    ev, E = ev[o], E[:, o]
    k = int(min(k, r))
    E = E[:, :k]
    # C = Za^H Za has eigenvectors u = conj(e) for a pattern Za(t) = c(t) e^T, hence
    # spatial pattern s = e^T Vt = u^H Vt and time course c(t) = Za(t) @ u
    spatial = (E.conj().T @ pca.spatial_scaled[:r].astype(np.complex128))   # (k, V)
    tc = (Za @ E).astype(np.complex64)                                        # (T, k)
    # rotate each mode so its amplitude-weighted mean phase is 0 (pure convention)
    for m in range(k):
        rot = np.exp(-1j * np.angle(np.sum(np.abs(spatial[m]) ** 2 * np.exp(1j * np.angle(spatial[m])))))
        spatial[m] *= rot
        tc[:, m] /= rot
    tc[~d.fit_rows] = np.nan
    finst = []
    for m in range(k):
        ph = np.unwrap(np.angle(tc[use, m]))
        a = np.abs(tc[use, m])
        f = np.diff(ph) * d.fps / (2 * np.pi)
        finst.append(float(np.sum(f * a[1:]) / max(a[1:].sum(), 1e-12)))
    dec = _finish(d, 'cpca', spatial.astype(np.complex64), temporal=tc, order=False, sign=None,
                  extras={'eig_frac_band': (ev[:k] / ev.sum()).real, 'freq_hz': np.asarray(finst), 'band': list(band)},
                  params={'k': k, 'rank': r, 'band': list(band)})
    dec.labels = [f'CPC{i + 1}' for i in range(k)]
    return dec
