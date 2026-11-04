# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/archive/dimred_v0/cluster.py
# Verbatim legacy code; reads v1 preprocessed.zarr / Z-MIP. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""
Coherence-based spectral clustering of fluorescence imaging data.

Implements the method described in:
  Ruetten et al., "Imaging cellular activity across all organs reveals
  body-wide circuits", Nature (2026), doi:10.1038/s41586-026-10979-6
  (Methods: "Coherence-based spectral clustering for identification of
  functional tissue ensembles")

Requires: numpy, scipy, scikit-learn
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Literal
import warnings

import numpy as np
from scipy.signal import get_window, detrend as sp_detrend
from scipy.linalg import eigh
from sklearn.cluster import KMeans


# --------------------------------------------------------------------------- #
#  Result container
# --------------------------------------------------------------------------- #
@dataclass
class CoherenceClusteringResult:
    labels: np.ndarray                 # (H, W) int, -1 = excluded pixel
    labels_flat: np.ndarray            # (N,) int labels of the retained units
    unit_index: np.ndarray             # (N,) flat index into the (Hb*Wb) binned grid
    coherence: Optional[np.ndarray]    # (N, N) float, coherence matrix C
    affinity: Optional[np.ndarray]     # (N, N) float, W = exp(-(1-C)/tau)
    embedding: np.ndarray              # (N, n_eig) spectral embedding
    eigenvalues: np.ndarray            # (n_eig,) eigenvalues of L_norm
    freqs: np.ndarray                  # (F,) frequencies used (Hz)
    cluster_traces: np.ndarray         # (n_clusters_found, T) mean trace per cluster
    n_windows: int                     # K, number of Welch windows
    nperseg: int
    bin_xy: int
    shape: Tuple[int, int]             # (H, W) of the binned grid


# --------------------------------------------------------------------------- #
#  Main entry point
# --------------------------------------------------------------------------- #
def coherence_spectral_clustering(
    movie: np.ndarray,
    fs: float,
    n_clusters: int = 400,
    tau: float = 0.3,
    *,
    window_minutes: float = 8.0,
    overlap: float = 0.8,
    window: str = "hann",
    coherence_mode: Literal["total_power", "product_of_sums",
                            "per_frequency"] = "total_power",
    freq_band: Tuple[Optional[float], Optional[float]] = (None, None),
    detrend: Literal["constant", "linear", None] = "constant",
    bin_xy: int = 1,
    mask: Optional[np.ndarray] = None,
    min_std: Optional[float] = None,
    min_mean: Optional[float] = None,
    n_eig: Optional[int] = None,
    row_normalize: bool = False,
    drop_first_eigvec: bool = False,
    n_init: int = 10,
    random_state: int = 0,
    freq_block: int = 8,
    dtype=np.float32,
    return_matrices: bool = True,
) -> CoherenceClusteringResult:
    """
    Cluster a (T, H, W) fluorescence movie into functional ensembles using
    coherence-based spectral clustering.

    Parameters
    ----------
    movie : ndarray, shape (T, H, W)
        Fluorescence time series (e.g. GCaMP). NaNs are allowed and are
        interpolated over in time.
    fs : float
        Sampling rate in Hz (frames / second, or volumes / second).
    n_clusters : int
        Number of k-means clusters.
    tau : float
        Kernel bandwidth in W = exp(-(1 - C) / tau).
    window_minutes : float
        Welch window length in minutes. Paper: ~8 min.
    overlap : float
        Fractional overlap between windows. Paper: 0.8.
    window : str
        Taper passed to scipy.signal.get_window. Paper: 'hann'.
    coherence_mode :
        'total_power'     -> eq. (13):  sum|Sxy|^2 / sum(Sxx * Syy)      [default]
        'product_of_sums' -> sum|Sxy|^2 / ((sum Sxx)(sum Syy))
        'per_frequency'   -> eq. (10):  mean_w |Sxy|^2/(Sxx Syy)  (classic MSC,
                             averaged over frequencies so it stays in [0, 1])
    freq_band : (fmin, fmax)
        Restrict the frequency sum (Hz). Strongly recommended: it cuts memory
        and removes bands you do not care about (e.g. > 0.5 Hz noise).
    detrend : 'constant' | 'linear' | None
        Per-segment detrending before tapering (Welch convention).
    bin_xy : int
        Spatial binning factor applied to H and W before clustering. Since the
        algorithm is O(N^2) in memory (N = number of units), binning is usually
        essential for raw pixel data.
    mask : (H, W) bool, optional
        True = include pixel. Applied after binning if its shape matches the
        binned grid, otherwise binned along with the data.
    min_std, min_mean : float, optional
        Additional automatic rejection of units by temporal SD / mean intensity.
    n_eig : int, optional
        Number of lowest eigenvectors of L_norm used as the embedding basis.
        Defaults to n_clusters.
    row_normalize : bool
        L2-normalize embedding rows (Ng–Jordan–Weiss variant). Off by default,
        matching the plain description in the paper.
    drop_first_eigvec : bool
        Drop the trivial constant eigenvector (eigenvalue ~0) before k-means.
    freq_block : int
        Number of frequencies processed per block (speed/memory trade-off).

    Returns
    -------
    CoherenceClusteringResult

    Notes
    -----
    * Coherence is invariant to per-unit scaling and offsets, so dF/F vs raw F
      does not change the result (only detrending / windowing do).
    * Memory: the coherence and affinity matrices are N x N with
      N = (H // bin_xy) * (W // bin_xy) minus masked pixels. N = 5,000 is ~100 MB
      per float32 matrix; N = 20,000 is ~1.6 GB per matrix. Bin or mask first.
    """
    movie = np.asarray(movie)
    if movie.ndim != 3:
        raise ValueError(f"movie must be (T, H, W); got shape {movie.shape}")
    T, H, W = movie.shape

    # ---------------- 1. spatial binning ---------------------------------- #
    data, (Hb, Wb) = _spatial_bin(movie.astype(np.float64), bin_xy)
    X = data.reshape(T, Hb * Wb).T                     # (N_all, T) unit x time

    # ---------------- 2. unit selection ----------------------------------- #
    keep = np.ones(Hb * Wb, dtype=bool)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape == (Hb, Wb):
            keep &= mask.ravel().astype(bool)
        elif mask.shape == (H, W):
            mb, _ = _spatial_bin(mask.astype(np.float64)[None], bin_xy)
            keep &= (mb[0].ravel() > 0.5)
        else:
            raise ValueError("mask shape must be (H, W) or the binned shape")

    X = _interpolate_nans(X)
    sd = X.std(axis=1)
    keep &= np.isfinite(sd) & (sd > 0)
    if min_std is not None:
        keep &= sd >= min_std
    if min_mean is not None:
        keep &= X.mean(axis=1) >= min_mean

    unit_index = np.flatnonzero(keep)
    N = unit_index.size
    if N < 2:
        raise ValueError("Fewer than 2 valid units after masking.")
    Xk = X[unit_index]                                  # (N, T)

    if N > 30000:
        warnings.warn(f"N = {N} units -> the N x N coherence matrix needs "
                      f"~{N * N * 4 / 1e9:.1f} GB in float32. "
                      f"Increase bin_xy or supply a mask.")

    # ---------------- 3. Welch segmentation + FFT ------------------------- #
    nperseg = int(round(window_minutes * 60.0 * fs))
    nperseg = max(8, min(nperseg, T))
    step = max(1, int(round(nperseg * (1.0 - overlap))))
    starts = np.arange(0, T - nperseg + 1, step)
    if starts.size == 0:
        raise ValueError(f"Recording too short: T={T} < nperseg={nperseg}. "
                         f"Reduce window_minutes.")
    K = starts.size
    if K < 3:
        warnings.warn(f"Only K={K} Welch windows: cross-spectral estimates "
                      f"will be very noisy (coherence biased toward 1).")

    taper = get_window(window, nperseg).astype(np.float64)
    freqs_all = np.fft.rfftfreq(nperseg, d=1.0 / fs)

    fmin, fmax = freq_band
    fsel = np.ones(freqs_all.size, dtype=bool)
    fsel[0] = False                                     # drop DC
    if fmin is not None:
        fsel &= freqs_all >= fmin
    if fmax is not None:
        fsel &= freqs_all <= fmax
    fidx = np.flatnonzero(fsel)
    if fidx.size == 0:
        raise ValueError("freq_band excludes all frequency bins.")
    freqs = freqs_all[fidx]
    F = fidx.size

    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    Xf = np.empty((N, K, F), dtype=cdtype)              # windowed spectra
    for k, s in enumerate(starts):
        seg = Xk[:, s:s + nperseg]
        if detrend is not None:
            seg = sp_detrend(seg, axis=1, type=detrend)
        Xf[:, k, :] = np.fft.rfft(seg * taper[None, :], axis=1)[:, fidx]

    # ---------------- 4. coherence matrix -------------------------------- #
    C = _coherence_matrix(Xf, mode=coherence_mode,
                          freq_block=freq_block, dtype=dtype)
    del Xf

    # ---------------- 5. affinity graph ---------------------------------- #
    A = np.exp(-(1.0 - C) / tau).astype(dtype)          # W_ij, PSD kernel
    np.fill_diagonal(A, np.exp(0.0))                    # C_ii = 1 -> W_ii = 1

    # ---------------- 6. normalized Laplacian + eigenvectors ------------- #
    n_eig = int(n_clusters if n_eig is None else n_eig)
    n_eig = max(2, min(n_eig, N))
    embedding, evals = _laplacian_embedding(A, n_eig)

    if drop_first_eigvec:
        embedding, evals = embedding[:, 1:], evals[1:]
    if row_normalize:
        nrm = np.linalg.norm(embedding, axis=1, keepdims=True)
        embedding = embedding / np.maximum(nrm, 1e-12)

    # ---------------- 7. k-means (k-means++ init) ------------------------ #
    km = KMeans(n_clusters=min(n_clusters, N), init="k-means++",
                n_init=n_init, random_state=random_state)
    labels_flat = km.fit_predict(np.ascontiguousarray(embedding, dtype=np.float64))

    # ---------------- 8. package outputs --------------------------------- #
    labels_binned = np.full(Hb * Wb, -1, dtype=np.int32)
    labels_binned[unit_index] = labels_flat
    labels_binned = labels_binned.reshape(Hb, Wb)
    labels_full = _upsample_labels(labels_binned, bin_xy, (H, W))

    uniq = np.unique(labels_flat)
    cluster_traces = np.stack([Xk[labels_flat == c].mean(axis=0) for c in uniq])

    return CoherenceClusteringResult(
        labels=labels_full,
        labels_flat=labels_flat,
        unit_index=unit_index,
        coherence=C if return_matrices else None,
        affinity=A if return_matrices else None,
        embedding=embedding,
        eigenvalues=evals,
        freqs=freqs,
        cluster_traces=cluster_traces,
        n_windows=K,
        nperseg=nperseg,
        bin_xy=bin_xy,
        shape=(Hb, Wb),
    )


# --------------------------------------------------------------------------- #
#  Core: pairwise coherence from windowed spectra
# --------------------------------------------------------------------------- #
def _coherence_matrix(Xf, mode="total_power", freq_block=8, dtype=np.float32):
    """
    Xf : (N, K, F) complex windowed Fourier coefficients.

    Welch cross-spectrum:  S_xy(w) = (1/K) sum_k  xhat_k(w) * conj(yhat_k(w))
    """
    N, K, F = Xf.shape

    # auto-spectra P[i, f] = S_ii(f), real, >= 0
    P = (np.einsum("nkf,nkf->nf", Xf, Xf.conj()).real / K).astype(np.float64)
    P = np.maximum(P, 1e-30)

    num = np.zeros((N, N), dtype=np.float64)

    if mode == "per_frequency":
        # classic magnitude-squared coherence averaged across frequency bins
        for f0 in range(0, F, freq_block):
            for f in range(f0, min(f0 + freq_block, F)):
                A = Xf[:, :, f]                             # (N, K)
                S = (A @ A.conj().T) / K                    # (N, N) complex
                mag2 = S.real.astype(np.float64) ** 2 + S.imag.astype(np.float64) ** 2
                num += mag2 / np.outer(P[:, f], P[:, f])
        C = num / F
    else:
        for f0 in range(0, F, freq_block):
            for f in range(f0, min(f0 + freq_block, F)):
                A = Xf[:, :, f]
                S = (A @ A.conj().T) / K
                num += S.real.astype(np.float64) ** 2 + S.imag.astype(np.float64) ** 2
        if mode == "total_power":                # eq. (13): sum_w Sxx(w) Syy(w)
            den = P @ P.T
        elif mode == "product_of_sums":          # (sum_w Sxx)(sum_w Syy)
            tot = P.sum(axis=1)
            den = np.outer(tot, tot)
        else:
            raise ValueError(f"unknown coherence_mode: {mode}")
        C = num / np.maximum(den, 1e-30)

    np.clip(C, 0.0, 1.0, out=C)
    C = 0.5 * (C + C.T)                          # enforce exact symmetry
    np.fill_diagonal(C, 1.0)
    return C.astype(dtype)


# --------------------------------------------------------------------------- #
#  Spectral embedding from L_norm = I - D^-1 W
# --------------------------------------------------------------------------- #
def _laplacian_embedding(A, n_eig):
    """
    Lowest n_eig eigenvectors of the random-walk Laplacian L = I - D^-1 W.

    L is not symmetric, but is similar to  L_sym = I - D^-1/2 W D^-1/2.
    If (lam, v) solves L_sym v = lam v, then u = D^-1/2 v solves L u = lam u,
    with identical eigenvalues -> solve the symmetric problem for stability.
    """
    A = np.asarray(A, dtype=np.float64)
    N = A.shape[0]
    d = A.sum(axis=1)
    d = np.maximum(d, 1e-12)
    dm12 = 1.0 / np.sqrt(d)

    S = A * dm12[:, None] * dm12[None, :]        # D^-1/2 W D^-1/2
    S = 0.5 * (S + S.T)

    # lowest eigenvalues of I - S  <=>  largest eigenvalues of S
    lo, hi = N - n_eig, N - 1
    evals_S, evecs_S = eigh(S, subset_by_index=[lo, hi])
    order = np.argsort(-evals_S)                 # descending in S = ascending in L
    evals_S, evecs_S = evals_S[order], evecs_S[:, order]

    embedding = evecs_S * dm12[:, None]          # back-transform: u = D^-1/2 v
    evals_L = 1.0 - evals_S
    return np.ascontiguousarray(embedding), evals_L


# --------------------------------------------------------------------------- #
#  Small utilities
# --------------------------------------------------------------------------- #
def _spatial_bin(movie, b):
    if b is None or b <= 1:
        return movie, movie.shape[1:]
    T, H, W = movie.shape
    Hb, Wb = H // b, W // b
    if Hb == 0 or Wb == 0:
        raise ValueError("bin_xy larger than image dimensions")
    trimmed = movie[:, :Hb * b, :Wb * b]
    out = trimmed.reshape(T, Hb, b, Wb, b).mean(axis=(2, 4))
    return out, (Hb, Wb)


def _upsample_labels(labels_binned, b, full_shape):
    if b is None or b <= 1:
        return labels_binned.astype(np.int32)
    H, W = full_shape
    up = np.repeat(np.repeat(labels_binned, b, axis=0), b, axis=1)
    out = np.full((H, W), -1, dtype=np.int32)
    out[:up.shape[0], :up.shape[1]] = up
    return out


def _interpolate_nans(X):
    """Linear interpolation of NaNs along time for each unit (rows of X)."""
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