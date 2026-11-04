# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/preprocess_tools/figures.py
# Verbatim legacy code; reads v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Figure-saving helpers for the preprocessing pipeline. Figures are written under
OUT_DIR/preprocess/{mask,reliability,qc}/ (created by ensure_preprocess_dirs).

capture_new_figures/save_figures let us reuse preprocess_methods.py's existing plot_* functions
(which call plt.show()) as figure-savers, without modifying that module or forcing a matplotlib
backend switch (which would disrupt interactive notebook plotting elsewhere in the same session).
"""
import os

import matplotlib.pyplot as plt
import numpy as np


def ensure_preprocess_dirs(out_dir):
    """Create OUT_DIR/preprocess/{mask,reliability,qc}/ and return their paths (plus 'root')."""
    base = os.path.join(out_dir, 'preprocess')
    dirs = {name: os.path.join(base, name) for name in ('mask', 'reliability', 'qc')}
    dirs['root'] = base
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def capture_new_figures(fn, *args, **kwargs):
    """Call fn and return the list of new matplotlib Figures it created (diffs plt.get_fignums())."""
    before = set(plt.get_fignums())
    fn(*args, **kwargs)
    after = set(plt.get_fignums())
    return [plt.figure(n) for n in sorted(after - before)]


def save_figures(figs, out_path, dpi=150):
    """Save one or more figures to out_path; if >1, suffix _0, _1, ... before the extension."""
    if not figs:
        return []
    root, ext = os.path.splitext(out_path)
    saved = []
    for i, fig in enumerate(figs):
        path = out_path if len(figs) == 1 else f'{root}_{i}{ext}'
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
    return saved


def plot_zncc_diagnostics(zncc_tz, bad_z, bad_tz, suggested_floor, chronic_floor):
    """Per-z mean-ZNCC bar chart (chronic-bad z highlighted) + (T,Z) heatmap with transient
    frame flags overlaid."""
    T, Z = zncc_tz.shape
    mean_z = np.nanmean(zncc_tz, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'width_ratios': [1, 2]})

    colors = np.where(bad_z, 'crimson', 'steelblue')
    axes[0].bar(np.arange(Z), mean_z, color=colors)
    axes[0].axhline(chronic_floor, color='r', ls='--', lw=1, label=f'chronic floor={chronic_floor:.2f}')
    axes[0].axhline(suggested_floor, color='g', ls=':', lw=1, label=f'auto knee={suggested_floor:.2f}')
    axes[0].set_xlabel('Z slice'); axes[0].set_ylabel('mean ZNCC')
    axes[0].set_title('Per-Z mean ZNCC (red bars = chronic-bad)')
    axes[0].legend(fontsize=8)

    im = axes[1].imshow(zncc_tz.T, aspect='auto', cmap='viridis', vmin=0, vmax=1, extent=[0, T, Z, 0])
    ys, xs = np.where(bad_tz.T)
    if len(xs):
        axes[1].scatter(xs, ys, s=2, color='red', label='transient flag')
        axes[1].legend(fontsize=8, loc='upper right')
    axes[1].set_xlabel('frame'); axes[1].set_ylabel('Z slice'); axes[1].set_title('ZNCC(t, z)')
    fig.colorbar(im, ax=axes[1], label='ZNCC', fraction=0.03)

    plt.tight_layout()
    return fig


def plot_voxel_reliability(reliability_map, valid_zhw, unreliable, n_slices=6):
    """Per-Z reliability (CV) maps with the flagged-unreliable-voxel contour overlaid."""
    Z = reliability_map.shape[0]
    z_idx = np.linspace(0, Z - 1, min(n_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(reliability_map[valid_zhw], [2, 98]) if valid_zhw.any() else (0, 1)

    fig, axes = plt.subplots(1, len(z_idx), figsize=(3 * len(z_idx), 3))
    for ax, z in zip(np.atleast_1d(axes), z_idx):
        h = ax.imshow(reliability_map[z], vmin=vmin, vmax=vmax, cmap='magma')
        ax.contour(unreliable[z], colors='cyan', linewidths=0.8)
        ax.set_title(f'Z={z}', fontsize=9); ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')
        fig.colorbar(h, ax=ax, fraction=0.046)
    plt.tight_layout()
    return fig


def plot_snr_refinement(rfp_ref, valid_before, valid_after, snr_map, n_slices=6):
    """Compare the mask before/after the post-ratio SNR-based voxel exclusion (see
    preprocess_steps/step4.py), plus the SNR map itself with the newly-excluded voxels outlined."""
    Z = rfp_ref.shape[0]
    z_idx = np.linspace(0, Z - 1, min(n_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])
    excluded = valid_before & ~valid_after
    snr_vals = snr_map[valid_before]
    snr_vmin, snr_vmax = np.nanpercentile(snr_vals, [2, 98]) if snr_vals.size else (0, 1)

    fig, axes = plt.subplots(3, len(z_idx), figsize=(3 * len(z_idx), 9))
    for j, z in enumerate(z_idx):
        axes[0, j].imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
        axes[0, j].contour(valid_before[z], colors='yellow', linewidths=1)
        axes[0, j].set_title(f'before SNR cut Z={z}', fontsize=8)

        axes[1, j].imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
        axes[1, j].contour(valid_after[z], colors='lime', linewidths=1)
        axes[1, j].contour(excluded[z], colors='red', linewidths=1)
        axes[1, j].set_title(f'after SNR cut Z={z} (red = removed)', fontsize=8)

        snr_z = np.where(valid_before[z], snr_map[z], np.nan)
        h = axes[2, j].imshow(snr_z, vmin=snr_vmin, vmax=snr_vmax, cmap='magma')
        axes[2, j].contour(excluded[z], colors='cyan', linewidths=1)
        axes[2, j].set_title(f'SNR Z={z} (cyan = removed)', fontsize=8)
        fig.colorbar(h, ax=axes[2, j], fraction=0.046)

        for ax in (axes[0, j], axes[1, j], axes[2, j]):
            ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')
    plt.tight_layout()
    return fig


def plot_mask_refinement(rfp_ref, valid_anat, valid_final, n_slices=6):
    """Side-by-side comparison of the anatomical-only mask vs the reliability-refined mask."""
    Z = rfp_ref.shape[0]
    z_idx = np.linspace(0, Z - 1, min(n_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])

    fig, axes = plt.subplots(2, len(z_idx), figsize=(3 * len(z_idx), 6))
    for j, z in enumerate(z_idx):
        axes[0, j].imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
        axes[0, j].contour(valid_anat[z], colors='yellow', linewidths=1)
        axes[0, j].set_title(f'anatomical Z={z}', fontsize=8)

        axes[1, j].imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
        axes[1, j].contour(valid_final[z], colors='lime', linewidths=1)
        axes[1, j].set_title(f'reliability-refined Z={z}', fontsize=8)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_xlabel('W (px)'); ax.set_ylabel('H (px)')
    plt.tight_layout()
    return fig
