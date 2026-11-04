# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/archive/dimred_v0/decompose.py
# Verbatim legacy code; reads v1 preprocessed.zarr / Z-MIP. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
# ==========================================================================
# g5ht_decompose.py
# PCA / ICA decomposition of preprocessed GRAB-5HT recordings.
#
# Convention: build a voxel-by-time matrix with TIME as samples -> X (T, n_vox)
#   PCA:  scores  = transform(X)  -> (T, k)   temporal components (time series)
#         components_            -> (k, n_vox) spatial maps
#   ICA (temporal): S = fit_transform(X) -> (T, k) independent time series
#         mixing_               -> (n_vox, k)      spatial maps
# ==========================================================================
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew
from sklearn.decomposition import PCA, FastICA

import plot_utils as pu
pu.default_plt_params()


# --------------------------------------------------------------------------
# Voxel matrix <-> volume bookkeeping
# --------------------------------------------------------------------------
@dataclass
class VoxelMatrix:
    X: np.ndarray            # (T, n_vox)  finite, time = samples
    keep: np.ndarray         # (Z*H*W,) bool  which flat voxels are kept
    shape_zhw: tuple         # (Z, H, W) to unflatten spatial maps
    fps: float


def build_voxel_matrix(proc, source='dRR0_filtered'):
    """
    Flatten a (T, Z, H, W) array to (T, n_vox), keeping only voxels that are
    finite across ALL frames (i.e. inside the valid mask and not NaN).
    """
    vol = getattr(proc, source)                       # (T, Z, H, W)
    T = vol.shape[0]
    Z, H, W = vol.shape[1:]
    flat = vol.reshape(T, -1)                          # (T, Z*H*W)
    keep = np.all(np.isfinite(flat), axis=0)           # (Z*H*W,)
    X = flat[:, keep]                                  # (T, n_vox)
    print(f'Voxel matrix: {X.shape}  (T x n_vox), kept {keep.sum()}/{keep.size} voxels')
    return VoxelMatrix(X=X, keep=keep, shape_zhw=(Z, H, W), fps=proc.cfg.fps)


def unflatten_map(weights_1d, vm: VoxelMatrix):
    """Scatter a (n_vox,) spatial-weight vector back into a (Z, H, W) volume (NaN elsewhere)."""
    full = np.full(vm.keep.size, np.nan, dtype=float)
    full[vm.keep] = weights_1d
    return full.reshape(vm.shape_zhw)


# --------------------------------------------------------------------------
# Sign convention
# --------------------------------------------------------------------------
def _fix_signs(time_series, spatial_maps):
    """
    PCA/ICA components are sign-ambiguous. Flip each so its spatial map is
    positively skewed (sparse positive foci -> conventional 'active' sign).
    time_series : (T, k),  spatial_maps : (k, n_vox)
    """
    for i in range(spatial_maps.shape[0]):
        if skew(spatial_maps[i]) < 0:
            spatial_maps[i] *= -1
            time_series[:, i] *= -1
    return time_series, spatial_maps


# --------------------------------------------------------------------------
# Decompositions
# --------------------------------------------------------------------------
@dataclass
class Decomposition:
    method: str
    time_series: np.ndarray      # (T, k) temporal components
    spatial_maps: np.ndarray     # (k, n_vox) spatial weights
    explained_var: Optional[np.ndarray]  # (k,) for PCA, else None
    model: object                # fitted sklearn object


def run_pca(vm: VoxelMatrix, n_components=20):
    """PCA over time. Centers each voxel's trace (per-voxel baseline removal)."""
    pca = PCA(n_components=n_components, svd_solver='randomized', random_state=0)
    scores = pca.fit_transform(vm.X)                   # (T, k) time series
    maps = pca.components_.copy()                      # (k, n_vox) spatial
    scores, maps = _fix_signs(scores, maps)
    print(f'PCA: {n_components} comps explain {pca.explained_variance_ratio_.sum():.1%} variance')
    return Decomposition('PCA', scores, maps, pca.explained_variance_ratio_, pca)


def run_ica(vm: VoxelMatrix, n_components=20, use_pca=False, n_pca=50,
            max_iter=2000, tol=1e-4):
    """
    ICA decomposition.

    use_pca=False : temporal ICA directly on X (T, n_vox)  — samples = time.
    use_pca=True  : PCA-reduce first, then ICA on the PCA scores.
                    Recovers spatially independent maps (samples = voxels);
                    time series are reconstructed as  mixing_.T @ temporal_pca.
                    This denoises and is much faster for large n_vox.

    Either way returns a Decomposition with:
        time_series  (T, k)      temporal components
        spatial_maps (k, n_vox)  spatial weights
    """
    if use_pca:
        assert n_components <= n_pca, \
            f"n_components ({n_components}) must be <= n_pca ({n_pca})"

        # PCA with voxels as samples -> spatial loadings + temporal patterns
        pca = PCA(n_components=n_pca, svd_solver='randomized', random_state=0)
        spatial_pca  = pca.fit_transform(vm.X.T)   # (n_vox, n_pca) spatial scores
        temporal_pca = pca.components_             # (n_pca, T)     time series

        # ICA on the PCA scores (whitening applied internally)
        ica = FastICA(n_components=n_components, whiten='unit-variance',
                      max_iter=max_iter, tol=tol, random_state=0)
        spatial_ica  = ica.fit_transform(spatial_pca)   # (n_vox, n_ica)
        #   mixing_ : (n_pca, n_ica) maps sources back to PCA dims
        temporal_ica = ica.mixing_.T @ temporal_pca     # (n_ica, T)

        maps   = spatial_ica.T          # (k, n_vox)
        scores = temporal_ica.T         # (T, k)
        print(f'ICA on {n_pca}-PC reduced data: {n_components} components '
              f'(PCA retained {pca.explained_variance_ratio_.sum():.1%} variance)')
    else:
        # temporal ICA directly on the raw voxel matrix
        ica = FastICA(n_components=n_components, whiten='unit-variance',
                      max_iter=max_iter, tol=tol, random_state=0)
        scores = ica.fit_transform(vm.X)     # (T, k) independent time series
        maps   = ica.mixing_.T.copy()        # (k, n_vox) spatial maps
        print(f'ICA (temporal, direct): {n_components} independent components')

    scores, maps = _fix_signs(scores, maps)

    # # order components by spatial map power (ICA has no intrinsic ordering)
    # order = np.argsort(-np.nanvar(maps, axis=1))
    # scores, maps = scores[:, order], maps[order]

    return Decomposition('ICA', scores, maps, None, ica)


# --------------------------------------------------------------------------
# Plotting: time series + max-Z spatial weight map, one row per component
# --------------------------------------------------------------------------
def plot_components(decomp: Decomposition, vm: VoxelMatrix,
                    n_show=10, cmap='RdBu_r', pct_clip=99):
    """
    For each of the first `n_show` components:
      left  : temporal component (time series, x-axis in seconds)
      right : max-Z projection of the spatial weight map (diverging, centered at 0)
    """
    k = min(n_show, decomp.time_series.shape[1])
    t = np.arange(decomp.time_series.shape[0]) / vm.fps

    fig, axes = plt.subplots(k, 3, figsize=(14, 1.7 * k),
                             gridspec_kw={'width_ratios': [2, 1.5, 0.75], 'wspace': 0.07, 'hspace': 0.3},
                             squeeze=False)

    

    for i in range(k):
        ax_ts, ax_zmap, ax_hmap = axes[i]

        # --- temporal component ---
        ax_ts.plot(t, decomp.time_series[:, i], lw=0.9, color='k')
        ax_ts.axhline(0, color='0.7', lw=0.5)
        lbl = f'{decomp.method} {i+1}'
        if decomp.explained_var is not None:
            lbl += f'  ({decomp.explained_var[i]:.1%} var)'
        ax_ts.set_ylabel(lbl, fontsize=9)
        if i == k - 1:
            ax_ts.set_xlabel('Time (s)')
        else:
            ax_ts.set_xticklabels([])

        # --- spatial weight map (max over Z) ---
        vol = unflatten_map(decomp.spatial_maps[i], vm)      # (Z, H, W)
        mip = np.nanmax(vol, axis=0)                          # max-Z projection
        mip = np.ma.masked_invalid(mip)
        vmax = np.nanpercentile(np.abs(decomp.spatial_maps[i]), pct_clip)
        im = ax_zmap.imshow(mip, cmap=cmap, vmin=-vmax, vmax=vmax)
        ax_zmap.set_xticks([]); ax_zmap.set_yticks([])
        fig.colorbar(im, ax=ax_zmap, shrink=0.8, aspect=10)

        
        # --- spatial weight map (max over W) ---
        vol = unflatten_map(decomp.spatial_maps[i], vm)      # (Z, H, W)
        mip = np.nanmax(vol, axis=2)                          # max-W projection
        mip = np.ma.masked_invalid(mip)
        vmax = np.nanpercentile(np.abs(decomp.spatial_maps[i]), pct_clip)
        im = ax_hmap.imshow(mip, cmap=cmap, vmin=-vmax, vmax=vmax)
        ax_hmap.set_xticks([]); ax_hmap.set_yticks([])
        fig.colorbar(im, ax=ax_hmap, shrink=0.8, aspect=10)

    fig.tight_layout()
    return fig, axes


def plot_scree(decomp: Decomposition, n_show=30):
    """PCA scree + cumulative explained variance."""
    if decomp.explained_var is None:
        print('Scree plot only available for PCA.'); return
    ev = decomp.explained_var[:n_show]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(np.arange(1, len(ev) + 1), ev, color='steelblue', label='individual')
    ax.set_xlabel('Component'); ax.set_ylabel('Explained variance ratio')
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, len(ev) + 1), np.cumsum(ev), 'k.-', label='cumulative')
    ax2.set_ylabel('Cumulative'); ax2.set_ylim(0, 1)
    fig.tight_layout()
    return fig