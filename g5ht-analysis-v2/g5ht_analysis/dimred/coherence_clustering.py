"""Coherence-based spectral clustering of fluorescence movies (Ruetten et al., Nature 2026,
doi:10.1038/s41586-026-10979-6) with split / absorb / merge post-processing.

Ported verbatim from ``g5ht-analysis/archive/dimred_v0/cluster_v2.py`` (the one piece of the v0 clustering with no
successor in ``g5ht_analysis.dimred``: the package only has a coherence *voxel cut*). The original works on a
(T, H, W) movie; :func:`cluster_dimred` runs it on a :class:`~g5ht_analysis.dimred.data.DimRedData` (z-projected
on the data grid) so it slots next to the other decompositions, and :func:`fig_clusters` draws the result.

    from g5ht_analysis.dimred.coherence_clustering import cluster_dimred, fig_clusters
    res = cluster_dimred(d, n_clusters=8, metric='coherence', similarity_kwargs=dict(window_minutes=2))
    fig_clusters(d, res)

Pipeline: prepare_units (bin / smooth / detrend / band-pass / common-mode regression / normalise) ->
compute_similarity (coherence, per-frequency coherence, correlation, lagged correlation, Euclidean) ->
cluster_from_similarity (spectral embedding of the similarity graph, k-means or contiguity-constrained Ward,
split connected components, absorb small clusters, majority filter, merge similar adjacent clusters).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Literal, Dict, Any
import warnings

import numpy as np
from scipy import ndimage
from scipy.signal import get_window, detrend as sp_detrend, butter, sosfiltfilt
from scipy.linalg import eigh
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.feature_extraction.image import grid_to_graph


# =========================================================================== #
#  Containers
# =========================================================================== #
@dataclass
class Prepared:
    X: np.ndarray            # (N, T) preprocessed traces used for similarity
    X_ref: np.ndarray        # (N, T) binned traces, only NaN-filled (for display)
    coords: np.ndarray       # (N, 2) [row, col] in binned-grid units (scaled)
    unit_index: np.ndarray   # (N,) flat index into binned grid
    grid_shape: Tuple[int, int]
    full_shape: Tuple[int, int]
    bin_xy: int
    fs: float
    amp: np.ndarray          # (N,) response amplitude (robust peak-to-baseline)
    keep2d: np.ndarray       # (Hb, Wb) bool


@dataclass
class Similarity:
    C: np.ndarray            # (N, N) affinity-like similarity in [0, 1]
    metric: str
    lag: Optional[np.ndarray] = None      # (N, N) best lag in frames (signed)
    freqs: Optional[np.ndarray] = None
    n_windows: Optional[int] = None
    prep: Optional[Prepared] = None
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClusterResult:
    labels: np.ndarray              # (H, W) int, -1 = excluded
    labels_grid: np.ndarray         # (Hb, Wb) int, -1 = excluded
    labels_flat: np.ndarray         # (N,)
    n_clusters: int
    cluster_traces: np.ndarray      # (k, T) mean of X_ref per cluster
    cluster_sizes: np.ndarray       # (k,)
    cluster_amp: np.ndarray         # (k,) mean amplitude per cluster
    embedding: np.ndarray
    eigenvalues: np.ndarray
    prep: Prepared
    info: Dict[str, Any] = field(default_factory=dict)


# =========================================================================== #
#  1. Preprocessing / unit definition
# =========================================================================== #
def prepare_units(
    movie: np.ndarray,
    fs: float,
    *,
    bin_xy: int = 1,
    smooth_xy: float = 0.0,
    smooth_t: float = 0.0,
    mask: Optional[np.ndarray] = None,
    min_std: Optional[float] = None,
    min_mean: Optional[float] = None,
    detrend: Literal["constant", "linear", None] = "linear",
    bandpass: Tuple[Optional[float], Optional[float]] = (None, None),
    common_mode: Literal["none", "regress"] = "none",
    normalize: Literal["zscore", "unit_norm", "none"] = "zscore",
    pixel_size: Tuple[float, float] = (1.0, 1.0),
) -> Prepared:
    """
    Turn a (T, H, W) movie into N unit traces plus spatial coordinates.

    smooth_xy : Gaussian sigma (in binned pixels) applied per frame. Even 0.5-1
                px dramatically reduces speckle in the resulting labels.
    smooth_t  : Gaussian sigma in frames applied along time (use for very noisy
                data; note it low-passes the signal, so keep it << event width).
    common_mode : 'regress' removes, per unit, its projection onto the global
                mean trace. Use this when every unit follows the same body-wide
                burst (your case) and you want the *residual* structure.
    normalize : 'zscore' -> shape-only (scale invariant, like coherence).
                'none'   -> keeps amplitude, so Euclidean metrics see gain.
    """
    movie = np.asarray(movie)
    if movie.ndim != 3:
        raise ValueError(f"movie must be (T, H, W); got {movie.shape}")
    T, H, W = movie.shape

    data = movie.astype(np.float64)
    data, (Hb, Wb) = _spatial_bin(data, bin_xy)
    if smooth_xy and smooth_xy > 0:
        data = ndimage.gaussian_filter(data, sigma=(0.0, smooth_xy, smooth_xy),
                                       mode="nearest")

    Xall = data.reshape(T, Hb * Wb).T                      # (N_all, T)
    Xall = _interpolate_nans(Xall)

    keep = np.ones(Hb * Wb, dtype=bool)
    if mask is not None:
        keep &= _binarize_mask(mask, (H, W), (Hb, Wb), bin_xy)
    finite = np.isfinite(Xall).all(axis=1)
    sd = Xall.std(axis=1)
    keep &= finite & (sd > 0)
    if min_std is not None:
        keep &= sd >= min_std
    if min_mean is not None:
        keep &= Xall.mean(axis=1) >= min_mean

    unit_index = np.flatnonzero(keep)
    if unit_index.size < 2:
        raise ValueError("Fewer than 2 valid units after masking.")
    X_ref = Xall[unit_index].copy()                        # display/traces

    # amplitude descriptor (robust, before any normalization)
    amp = np.percentile(X_ref, 98, axis=1) - np.percentile(X_ref, 10, axis=1)

    X = X_ref.copy()
    if smooth_t and smooth_t > 0:
        X = ndimage.gaussian_filter1d(X, sigma=smooth_t, axis=1, mode="nearest")
    if detrend is not None:
        X = sp_detrend(X, axis=1, type=detrend)
    fmin, fmax = bandpass
    if fmin is not None or fmax is not None:
        X = _bandpass(X, fs, fmin, fmax)
    if common_mode == "regress":
        g = X.mean(axis=0)
        g = g - g.mean()
        gg = float(g @ g)
        if gg > 0:
            X = X - np.outer((X @ g) / gg, g)
    if normalize == "zscore":
        X = X - X.mean(axis=1, keepdims=True)
        X = X / np.maximum(X.std(axis=1, keepdims=True), 1e-12)
    elif normalize == "unit_norm":
        X = X - X.mean(axis=1, keepdims=True)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    rows, cols = np.unravel_index(unit_index, (Hb, Wb))
    coords = np.stack([rows * pixel_size[0], cols * pixel_size[1]], axis=1).astype(float)

    return Prepared(X=X.astype(np.float64), X_ref=X_ref, coords=coords,
                    unit_index=unit_index, grid_shape=(Hb, Wb), full_shape=(H, W),
                    bin_xy=bin_xy, fs=fs, amp=amp, keep2d=keep.reshape(Hb, Wb))


# =========================================================================== #
#  2. Similarity: coherence OR correlation family
# =========================================================================== #
def compute_similarity(
    prep: Prepared,
    metric: Literal["coherence", "coherence_perfreq", "correlation",
                    "lagged_correlation", "euclidean"] = "coherence",
    *,
    # --- coherence (Welch) parameters ---
    window_minutes: float = 8.0,
    nperseg: Optional[int] = None,
    overlap: float = 0.8,
    window: str = "hann",
    freq_band: Tuple[Optional[float], Optional[float]] = (None, None),
    seg_detrend: Literal["constant", "linear", None] = "constant",
    freq_block: int = 8,
    # --- correlation parameters ---
    negative: Literal["clip", "shift", "abs"] = "clip",
    max_lag_s: float = 0.0,
    # --- euclidean parameters ---
    euclid_sigma_quantile: float = 0.25,
    dtype=np.float32,
) -> Similarity:
    """
    Pairwise similarity C in [0, 1].

    metric
    ------
    'coherence'          eq. (13): sum|Sxy|^2 / sum(Sxx*Syy)   (paper default)
    'coherence_perfreq'  eq. (10) averaged over frequency bins
    'correlation'        Pearson r, mapped to [0,1] by `negative`
    'lagged_correlation' max over lags |l| <= max_lag_s*fs of r(l); also returns
                         the argmax lag matrix (useful for wave/ordering analysis)
    'euclidean'          C = exp(-d^2 / 2 sigma^2), d = RMS distance between
                         traces. AMPLITUDE-SENSITIVE -> use with
                         prepare_units(normalize='none'). This is the metric that
                         will separate strong- from weak-responding tissue when
                         all waveforms have the same shape.
    """
    X = prep.X
    N, T = X.shape
    fs = prep.fs

    if metric in ("coherence", "coherence_perfreq"):
        if nperseg is None:
            nperseg = int(round(window_minutes * 60.0 * fs))
        nperseg = int(max(8, min(nperseg, T)))
        step = max(1, int(round(nperseg * (1.0 - overlap))))
        starts = np.arange(0, T - nperseg + 1, step)
        if starts.size == 0:
            raise ValueError(f"T={T} < nperseg={nperseg}: shorten the window.")
        K = starts.size
        if K < 5:
            warnings.warn(f"Only K={K} Welch windows -> coherence is strongly "
                          f"biased toward 1 and clusters will be noise-driven. "
                          f"Reduce window_minutes / nperseg.")
        taper = get_window(window, nperseg)
        f_all = np.fft.rfftfreq(nperseg, d=1.0 / fs)
        sel = np.ones(f_all.size, bool)
        sel[0] = False
        if freq_band[0] is not None:
            sel &= f_all >= freq_band[0]
        if freq_band[1] is not None:
            sel &= f_all <= freq_band[1]
        fidx = np.flatnonzero(sel)
        if fidx.size == 0:
            raise ValueError("freq_band excludes all bins.")
        cdt = np.complex64 if dtype == np.float32 else np.complex128
        Xf = np.empty((N, K, fidx.size), dtype=cdt)
        for k, s in enumerate(starts):
            seg = X[:, s:s + nperseg]
            if seg_detrend is not None:
                seg = sp_detrend(seg, axis=1, type=seg_detrend)
            Xf[:, k, :] = np.fft.rfft(seg * taper[None, :], axis=1)[:, fidx]
        mode = "total_power" if metric == "coherence" else "per_frequency"
        C = _coherence_matrix(Xf, mode=mode, freq_block=freq_block, dtype=dtype)
        return Similarity(C=C, metric=metric, freqs=f_all[fidx], n_windows=K,
                          prep=prep, info=dict(nperseg=nperseg, overlap=overlap))

    if metric in ("correlation", "lagged_correlation"):
        Z = X - X.mean(axis=1, keepdims=True)
        Z /= np.maximum(Z.std(axis=1, keepdims=True), 1e-12)
        Z = Z.astype(np.float32)
        R = (Z @ Z.T) / T
        lagmat = None
        if metric == "lagged_correlation":
            L = int(round(max_lag_s * fs))
            if L > 0:
                best = R.copy()
                lagmat = np.zeros_like(R, dtype=np.int16)
                for l in range(1, L + 1):
                    Rl = (Z[:, l:] @ Z[:, :T - l].T) / (T - l)   # i leads j by l
                    upd = Rl > best
                    best[upd] = Rl[upd]
                    lagmat[upd] = l
                    Rt = Rl.T
                    upd = Rt > best
                    best[upd] = Rt[upd]
                    lagmat[upd] = -l
                R = best
                lagmat = lagmat - lagmat.T          # antisymmetrize
        C = _map_to_unit(R, negative)
        C = 0.5 * (C + C.T)
        np.fill_diagonal(C, 1.0)
        return Similarity(C=C.astype(dtype), metric=metric, lag=lagmat, prep=prep,
                          info=dict(negative=negative, max_lag_s=max_lag_s))

    if metric == "euclidean":
        Xf32 = X.astype(np.float32)
        sq = (Xf32 ** 2).sum(axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Xf32 @ Xf32.T), 0.0)
        D2 /= T                                     # mean squared difference
        off = D2[np.triu_indices_from(D2, k=1)]
        sigma2 = max(np.quantile(off, euclid_sigma_quantile), 1e-12)
        C = np.exp(-D2 / (2.0 * sigma2))
        C = 0.5 * (C + C.T)
        np.fill_diagonal(C, 1.0)
        return Similarity(C=C.astype(dtype), metric=metric, prep=prep,
                          info=dict(sigma=float(np.sqrt(sigma2))))

    raise ValueError(f"unknown metric {metric!r}")


# =========================================================================== #
#  3. Clustering with spatial regularization + label cleanup
# =========================================================================== #
def cluster_from_similarity(
    sim: Similarity,
    n_clusters: int = 10,
    *,
    tau: float = 0.3,
    kernel: Literal["exp_tau", "linear"] = "exp_tau",
    # ---- spatial regularization ----
    spatial_lambda: Optional[float] = None,   # soft: multiply W by exp(-d/lambda)
    spatial_max_dist: Optional[float] = None, # hard: W = 0 beyond this distance
    coord_weight: float = 0.0,                # append scaled coords to embedding
    amp_weight: float = 0.0,                  # append log-amplitude feature
    # ---- embedding / assignment ----
    n_eig: Optional[int] = None,
    row_normalize: bool = False,
    drop_first_eigvec: bool = True,
    method: Literal["kmeans", "ward"] = "ward",
    n_init: int = 20,
    random_state: int = 0,
    # ---- post-processing ----
    split_components: bool = True,
    connectivity: Literal[1, 2] = 2,          # 1 = 4-conn, 2 = 8-conn
    min_cluster_size: int = 0,
    majority_iters: int = 0,
    merge_corr_threshold: Optional[float] = None,
    merge_requires_adjacency: bool = True,
) -> ClusterResult:
    """
    Spectral embedding of the similarity graph followed by k-means or
    contiguity-constrained Ward, then spatial label cleanup.

    Recommended for spatially coherent tissue ensembles:
        spatial_lambda ~ 3-8 binned px, spatial_max_dist ~ 2-4 x lambda,
        method='ward' (guarantees connected clusters), split_components=True,
        min_cluster_size ~ 10-30 px, majority_iters=1.
    """
    prep = sim.prep
    C = np.asarray(sim.C, dtype=np.float64)
    N = C.shape[0]

    # --- affinity -------------------------------------------------------- #
    if kernel == "exp_tau":
        W = np.exp(-(1.0 - C) / tau)
    else:
        W = C.copy()

    if spatial_lambda is not None or spatial_max_dist is not None:
        D = _pdist_coords(prep.coords)
        if spatial_lambda is not None:                    # truncated exponential
            W *= np.exp(-D / float(spatial_lambda))
        if spatial_max_dist is not None:
            W[D > float(spatial_max_dist)] = 0.0
        del D
    np.fill_diagonal(W, 1.0)

    # --- spectral embedding of L = I - D^-1 W ----------------------------- #
    n_eig_use = int(n_eig if n_eig is not None else max(4, min(n_clusters + 2, N)))
    n_eig_use = max(2, min(n_eig_use, N))
    emb, evals = _laplacian_embedding(W, n_eig_use)
    if drop_first_eigvec and emb.shape[1] > 1:
        emb, evals = emb[:, 1:], evals[1:]
    if row_normalize:
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    F = emb / np.maximum(emb.std(axis=0, keepdims=True), 1e-12)   # whiten scales
    extra = []
    if coord_weight > 0:
        Ck = prep.coords - prep.coords.mean(0)
        Ck = Ck / max(Ck.std(), 1e-12)
        extra.append(coord_weight * Ck)
    if amp_weight > 0:
        a = np.log10(np.maximum(prep.amp, 1e-6))
        a = (a - a.mean()) / max(a.std(), 1e-12)
        extra.append(amp_weight * a[:, None])
    if extra:
        F = np.hstack([F] + extra)
    F = np.ascontiguousarray(F, dtype=np.float64)

    # --- assignment ------------------------------------------------------ #
    k = int(min(n_clusters, N))
    if method == "kmeans":
        labels = KMeans(n_clusters=k, init="k-means++", n_init=n_init,
                        random_state=random_state).fit_predict(F)
    elif method == "ward":
        graph = grid_to_graph(prep.grid_shape[0], prep.grid_shape[1],
                              mask=prep.keep2d)               # 4-connectivity
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward",
                                         connectivity=graph).fit_predict(F)
    else:
        raise ValueError(f"unknown method {method!r}")

    # --- spatial cleanup -------------------------------------------------- #
    grid = _to_grid(labels, prep)
    if split_components:
        grid = _split_connected(grid, connectivity=connectivity)
    if min_cluster_size > 0:
        grid = _absorb_small(grid, min_cluster_size, connectivity=connectivity)
    for _ in range(int(majority_iters)):
        grid = _majority_filter(grid)
    grid = _relabel_consecutive(grid)

    labels_flat = grid.ravel()[prep.unit_index]
    if merge_corr_threshold is not None:
        labels_flat, grid = _merge_similar(labels_flat, grid, prep,
                                           merge_corr_threshold,
                                           require_adjacency=merge_requires_adjacency,
                                           connectivity=connectivity)

    uniq = np.unique(labels_flat[labels_flat >= 0])
    traces = np.stack([prep.X_ref[labels_flat == c].mean(0) for c in uniq]) \
        if uniq.size else np.zeros((0, prep.X_ref.shape[1]))
    sizes = np.array([(labels_flat == c).sum() for c in uniq])
    camp = np.array([prep.amp[labels_flat == c].mean() for c in uniq])

    return ClusterResult(
        labels=_upsample_labels(grid, prep.bin_xy, prep.full_shape),
        labels_grid=grid, labels_flat=labels_flat, n_clusters=int(uniq.size),
        cluster_traces=traces, cluster_sizes=sizes, cluster_amp=camp,
        embedding=F, eigenvalues=evals, prep=prep,
        info=dict(metric=sim.metric, requested_k=k, method=method,
                  tau=tau, spatial_lambda=spatial_lambda,
                  spatial_max_dist=spatial_max_dist,
                  n_windows=sim.n_windows),
    )


# =========================================================================== #
#  4. One-call wrapper
# =========================================================================== #
def cluster_functional_ensembles(movie, fs, n_clusters=10, *,
                                 metric="coherence", prepare_kwargs=None,
                                 similarity_kwargs=None, **cluster_kwargs):
    """Convenience wrapper: prepare_units -> compute_similarity -> cluster."""
    prep = prepare_units(movie, fs, **(prepare_kwargs or {}))
    sim = compute_similarity(prep, metric=metric, **(similarity_kwargs or {}))
    return cluster_from_similarity(sim, n_clusters=n_clusters, **cluster_kwargs)


# =========================================================================== #
#  Internals
# =========================================================================== #
def _coherence_matrix(Xf, mode="total_power", freq_block=8, dtype=np.float32):
    N, K, F = Xf.shape
    P = np.maximum(np.einsum("nkf,nkf->nf", Xf, Xf.conj()).real / K, 1e-30).astype(np.float64)
    num = np.zeros((N, N), dtype=np.float64)
    if mode == "per_frequency":
        for f0 in range(0, F, freq_block):
            for f in range(f0, min(f0 + freq_block, F)):
                A = Xf[:, :, f]
                S = (A @ A.conj().T) / K
                num += (S.real.astype(np.float64) ** 2 + S.imag.astype(np.float64) ** 2) \
                       / np.outer(P[:, f], P[:, f])
        C = num / F
    else:
        for f0 in range(0, F, freq_block):
            for f in range(f0, min(f0 + freq_block, F)):
                A = Xf[:, :, f]
                S = (A @ A.conj().T) / K
                num += S.real.astype(np.float64) ** 2 + S.imag.astype(np.float64) ** 2
        C = num / np.maximum(P @ P.T, 1e-30)
    np.clip(C, 0.0, 1.0, out=C)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return C.astype(dtype)


def _laplacian_embedding(A, n_eig):
    """Lowest n_eig eigenvectors of L = I - D^-1 W, via the symmetric surrogate."""
    A = np.asarray(A, dtype=np.float64)
    N = A.shape[0]
    d = np.maximum(A.sum(axis=1), 1e-12)
    dm12 = 1.0 / np.sqrt(d)
    S = A * dm12[:, None] * dm12[None, :]
    S = 0.5 * (S + S.T)
    ev, V = eigh(S, subset_by_index=[N - n_eig, N - 1])
    order = np.argsort(-ev)
    ev, V = ev[order], V[:, order]
    return np.ascontiguousarray(V * dm12[:, None]), 1.0 - ev


def _map_to_unit(R, negative):
    if negative == "clip":
        return np.clip(R, 0.0, 1.0)
    if negative == "shift":
        return np.clip(0.5 * (R + 1.0), 0.0, 1.0)
    if negative == "abs":
        return np.clip(np.abs(R), 0.0, 1.0)
    raise ValueError(negative)


def _pdist_coords(coords):
    sq = (coords ** 2).sum(1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * coords @ coords.T, 0.0)
    return np.sqrt(D2)


def _to_grid(labels_flat, prep):
    g = np.full(prep.grid_shape[0] * prep.grid_shape[1], -1, dtype=np.int32)
    g[prep.unit_index] = labels_flat
    return g.reshape(prep.grid_shape)


def _split_connected(grid, connectivity=2):
    st = ndimage.generate_binary_structure(2, connectivity)
    out = np.full_like(grid, -1)
    nxt = 0
    for c in np.unique(grid[grid >= 0]):
        lab, n = ndimage.label(grid == c, structure=st)
        for i in range(1, n + 1):
            out[lab == i] = nxt
            nxt += 1
    return out


def _absorb_small(grid, min_size, connectivity=2):
    grid = grid.copy()
    st = ndimage.generate_binary_structure(2, connectivity)
    for _ in range(200):
        labs, counts = np.unique(grid[grid >= 0], return_counts=True)
        small = labs[counts < min_size]
        if small.size == 0:
            break
        grid[np.isin(grid, small)] = -1
        # grow surviving labels into the holes by majority vote
        for _ in range(50):
            holes = (grid == -1)
            if not holes.any():
                break
            newg = _majority_filter(grid, only_where=holes, ignore_unlabeled=True)
            if np.array_equal(newg, grid):
                break
            grid = newg
        grid = _split_connected(grid, connectivity)
    return grid


def _majority_filter(grid, only_where=None, ignore_unlabeled=True):
    labs = np.unique(grid[grid >= 0])
    if labs.size == 0:
        return grid
    kern = np.ones((3, 3))
    counts = np.stack([ndimage.convolve((grid == c).astype(np.float32), kern,
                                        mode="constant", cval=0.0) for c in labs])
    best = labs[np.argmax(counts, axis=0)]
    valid = counts.max(axis=0) > 0
    out = grid.copy()
    m = valid if only_where is None else (valid & only_where)
    if ignore_unlabeled:
        m = m & (only_where if only_where is not None else np.ones_like(valid))
    out[m] = best[m]
    if only_where is None:
        out[grid == -1] = -1                       # never fill background
    return out


def _merge_similar(labels_flat, grid, prep, thresh, require_adjacency=True,
                   connectivity=2):
    labs = np.unique(labels_flat[labels_flat >= 0])
    if labs.size < 2:
        return labels_flat, grid
    T = prep.X_ref.shape[1]
    M = np.stack([prep.X_ref[labels_flat == c].mean(0) for c in labs])
    M = M - M.mean(1, keepdims=True)
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    R = M @ M.T
    adj = _cluster_adjacency(grid, labs, connectivity) if require_adjacency else \
        np.ones((labs.size,) * 2, bool)
    parent = np.arange(labs.size)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    iu = np.triu_indices(labs.size, k=1)
    order = np.argsort(-R[iu])
    for idx in order:
        i, j = iu[0][idx], iu[1][idx]
        if R[i, j] < thresh or not adj[i, j]:
            continue
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    remap = {int(labs[i]): int(labs[find(i)]) for i in range(labs.size)}
    new_flat = np.array([remap.get(int(v), -1) if v >= 0 else -1 for v in labels_flat],
                        dtype=np.int32)
    new_grid = _relabel_consecutive(_to_grid(new_flat, prep))
    return new_grid.ravel()[prep.unit_index], new_grid


def _cluster_adjacency(grid, labs, connectivity=2):
    st = ndimage.generate_binary_structure(2, connectivity)
    n = labs.size
    adj = np.zeros((n, n), bool)
    for a, c in enumerate(labs):
        dil = ndimage.binary_dilation(grid == c, structure=st)
        touching = np.unique(grid[dil & (grid >= 0)])
        for t in touching:
            b = int(np.searchsorted(labs, t))
            if b < n and labs[b] == t:
                adj[a, b] = adj[b, a] = True
    np.fill_diagonal(adj, False)
    return adj


def _relabel_consecutive(grid):
    out = np.full_like(grid, -1)
    for new, old in enumerate(np.unique(grid[grid >= 0])):
        out[grid == old] = new
    return out


def _spatial_bin(movie, b):
    if b is None or b <= 1:
        return movie, movie.shape[1:]
    T, H, W = movie.shape
    Hb, Wb = H // b, W // b
    if Hb == 0 or Wb == 0:
        raise ValueError("bin_xy larger than image size")
    return movie[:, :Hb * b, :Wb * b].reshape(T, Hb, b, Wb, b).mean(axis=(2, 4)), (Hb, Wb)


def _upsample_labels(grid, b, full_shape):
    if b is None or b <= 1:
        return grid.astype(np.int32)
    H, W = full_shape
    up = np.repeat(np.repeat(grid, b, axis=0), b, axis=1)
    out = np.full((H, W), -1, dtype=np.int32)
    out[:up.shape[0], :up.shape[1]] = up
    return out


def _binarize_mask(mask, full_shape, grid_shape, b):
    mask = np.asarray(mask)
    if mask.shape == grid_shape:
        return mask.ravel().astype(bool)
    if mask.shape == full_shape:
        mb, _ = _spatial_bin(mask.astype(np.float64)[None], b)
        return (mb[0].ravel() > 0.5)
    raise ValueError("mask must have full (H, W) or binned shape")


def _bandpass(X, fs, fmin, fmax):
    nyq = 0.5 * fs
    if fmin is not None and fmax is not None:
        sos = butter(2, [fmin / nyq, min(fmax / nyq, 0.99)], btype="band", output="sos")
    elif fmin is not None:
        sos = butter(2, fmin / nyq, btype="high", output="sos")
    else:
        sos = butter(2, min(fmax / nyq, 0.99), btype="low", output="sos")
    return sosfiltfilt(sos, X, axis=1)


def _interpolate_nans(X):
    if not np.isnan(X).any():
        return X
    X = X.copy()
    t = np.arange(X.shape[1])
    for i in range(X.shape[0]):
        bad = np.isnan(X[i])
        if bad.all():
            X[i] = 0.0
        elif bad.any():
            X[i, bad] = np.interp(t[bad], t[~bad], X[i, ~bad])
    return X


# =========================================================================== #
#  DimRedData adapter + figure (new)
# =========================================================================== #
def dimred_movie(d, reduce: str = "max") -> np.ndarray:
    """(T, H, W) z-projection of a DimRedData's dR/R0 on its (pooled) grid; NaN outside the fit rows / tissue."""
    T = d.Y.shape[0]
    out = np.full((T,) + tuple(d.grid_shape[1:]), np.nan, np.float32)
    fn = np.nanmax if reduce == "max" else np.nanmean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in np.flatnonzero(d.fit_rows):
            out[t] = fn(d.to_volume(d.Y[t]), axis=0)
    return out


def cluster_dimred(d, n_clusters: int = 8, metric: str = "coherence", reduce: str = "max",
                   prepare_kwargs: dict = None, similarity_kwargs: dict = None, **cluster_kwargs) -> ClusterResult:
    """``cluster_functional_ensembles`` on the z-projected DimRedData (fit rows only; NaN frames interpolated).

    Defaults chosen for the pooled grid: no extra binning, 1-px smoothing, common-mode regression (the global
    encounter response dominates every voxel), contiguity-constrained Ward, small clusters absorbed."""
    movie = dimred_movie(d, reduce)[d.fit_rows]
    pk = dict(bin_xy=1, smooth_xy=1.0, common_mode="regress", normalize="zscore",
              mask=np.isfinite(movie).mean(0) > 0.8)
    pk.update(prepare_kwargs or {})
    ck = dict(method="ward", split_components=True, min_cluster_size=10, majority_iters=1)
    ck.update(cluster_kwargs)
    res = cluster_functional_ensembles(movie, d.fps, n_clusters, metric=metric, prepare_kwargs=pk,
                                       similarity_kwargs=similarity_kwargs, **ck)
    res.info["fit_rows"] = np.flatnonzero(d.fit_rows)
    res.info["reduce"] = reduce
    return res


def cluster_summary(res: ClusterResult):
    """One row per cluster: size (units), mean amplitude, and the pairwise mean similarity inside vs outside."""
    import pandas as pd
    rows = []
    for c in range(res.n_clusters):
        m = res.labels_flat == c
        rows.append({"cluster": c, "size": int(m.sum()), "amplitude": float(res.cluster_amp[c]),
                     "trace_std": float(np.std(res.cluster_traces[c]))})
    return pd.DataFrame(rows).set_index("cluster")


def fig_clusters(d, res: ClusterResult, max_traces: int = 12):
    """Label map on the grid (top view) and the mean trace of every cluster (offset), coloured consistently."""
    import matplotlib.pyplot as plt
    k = res.n_clusters
    cmap = plt.get_cmap("tab20", max(k, 1))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1.2, 2]})
    lab = np.where(res.labels_grid >= 0, res.labels_grid, np.nan)
    ax[0].imshow(lab, cmap=cmap, vmin=-0.5, vmax=max(k, 1) - 0.5, interpolation="nearest")
    ax[0].set_title(f"{k} coherence clusters ({res.info.get('metric')}, {res.info.get('method')})")
    ax[0].set_xticks([]); ax[0].set_yticks([])
    t = d.t_s[res.info["fit_rows"]] if "fit_rows" in res.info else np.arange(res.cluster_traces.shape[1]) / d.fps
    off = 0.0
    step = np.nanpercentile(np.abs(res.cluster_traces), 98) * 2.5 if k else 1.0
    for c in range(min(k, max_traces)):
        y = res.cluster_traces[c]
        ax[1].plot(t, y - np.nanmean(y) + off, color=cmap(c), lw=0.9, label=f"{c} (n={res.cluster_sizes[c]})")
        off -= step
    if d.encounter_frame is not None:
        ax[1].axvline(d.t_s[d.encounter_frame], color="k", ls="--", lw=0.8)
    ax[1].set_yticks([]); ax[1].set_xlabel("time (s)"); ax[1].set_title("cluster mean traces (offset)")
    ax[1].legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    return fig
