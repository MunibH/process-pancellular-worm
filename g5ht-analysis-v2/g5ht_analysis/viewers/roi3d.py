"""3-D overlay of the labelme ROIs on the RFP anatomy (plotly; was ``preprocess_qc_dash.ipynb`` §'Manual ROIs').

    fig = plot_3d_overlay(ds_or_nd2, downsample=3, ref_threshold=100, out_html='roi_overlay.html')

The ROI volume (``roi.tif``, native resolution, labels in the canonical order of
``g5ht_processing.preproc.access.ROI_LABELS``) is drawn as one isosurface per label; the reference is the fixed
frame's RFP channel (native) or ``rfp_ref`` from preprocessed.zarr (binned; pass ``ref='rfp_ref'``). Voxel
spacing (z, y, x) defaults to the physical anisotropy of the native volume (1.08 / 0.36 = 3, 1, 1).
"""
from __future__ import annotations

import os

import numpy as np

from g5ht_processing.common.datasets import Dataset
from g5ht_processing.preproc.access import ROI_COLORS, load_roi, roi_color

from ..common.paths import fig_dir

NATIVE_SPACING = (3.0, 1.0, 1.0)      # z, y, x in units of the in-plane pixel (1.08 / 0.36)


def build_coords(shape, spacing):
    """3-D coordinate grids matching an array of shape (Z, Y, X) with anisotropic voxel spacing."""
    z = np.arange(shape[0]) * spacing[0]
    y = np.arange(shape[1]) * spacing[1]
    x = np.arange(shape[2]) * spacing[2]
    Zc, Yc, Xc = np.meshgrid(z, y, x, indexing='ij')
    return Xc, Yc, Zc


def load_inputs(target, ref: str = 'fixed'):
    """(roi (Z,H,W) int, labels, reference (Z,H,W) float, spacing). ``ref``: 'fixed' = fixed-frame RFP (native),
    'rfp_ref' = binned reference from preprocessed.zarr (ROIs downsampled to match)."""
    import tifffile
    ds = Dataset.from_path(target) if not isinstance(target, Dataset) else target
    roi, labels = load_roi(ds.dir)
    if ref == 'fixed':
        f = ds.fixed_tif
        if f is None:
            raise FileNotFoundError(f'no fixed_NNNN.tif in {ds.dir}')
        reference = tifffile.imread(f)[:, 1].astype(np.float32)
        return roi, labels, reference, NATIVE_SPACING
    from g5ht_processing.preproc import load_preprocessed
    from g5ht_processing.preproc.access import downsample_roi
    pp = load_preprocessed(ds)
    b = int(pp.meta.get('params', {}).get('bin_hw', 3))
    shape = tuple(np.asarray(pp.rfp_ref).shape)
    roi_b = np.zeros(shape, int)
    for i in range(1, int(roi.max()) + 1):
        roi_b[downsample_roi(roi == i, b, shape)] = i
    return roi_b, labels, np.asarray(pp.rfp_ref, np.float32), (1.0, 1.0, 1.0)


def fig_roi_overlay_2d(target, ref: str = 'fixed', figsize=(12, 6)):
    """z-max of the ROIs over the z-max of the reference (the 2-D check of the labels)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    roi, labels, reference, _ = load_inputs(target, ref)
    colors = [roi_color(lab, i) for i, lab in enumerate(labels)]
    cmap = ListedColormap(colors)
    cmap.set_bad(color='none')
    norm = BoundaryNorm(np.arange(0.5, len(colors) + 1.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(np.nanmax(reference, 0), cmap='gray', vmin=np.nanpercentile(reference, 5), vmax=np.nanpercentile(reference, 99.5))
    ax.imshow(np.ma.masked_equal(np.nanmax(roi, axis=0), 0), cmap=cmap, norm=norm, alpha=0.5)
    for i, lab in enumerate(labels):
        ax.plot([], [], color=colors[i], lw=4, label=lab)
    ax.legend(fontsize=8, loc='upper right')
    ax.axis('off')
    return fig


def plot_3d_overlay(target, ref: str = 'fixed', show_ref: bool = True, show_roi: bool = True, ref_threshold=None,
                    ref_opacity: float = 0.15, ref_surface_count: int = 15, roi_opacity: float = 0.7,
                    downsample: int = 1, out_html: str = None, spacing=None):
    """Interactive 3-D figure: the reference as a translucent volume (``ref_threshold`` = absolute intensity below
    which nothing is drawn; None = 5th percentile) and one isosurface per ROI label. ``downsample`` strides every
    axis (3 keeps the HTML small). Writes ``out_html`` (default figures/viewers/<dataset>_roi3d.html) and returns
    the plotly Figure."""
    import plotly.graph_objects as go
    roi, labels, reference, sp = load_inputs(target, ref)
    spacing = spacing or sp
    fig = go.Figure()

    def ds(a):
        return a[::downsample, ::downsample, ::downsample] if downsample > 1 else a

    eff = tuple(s * downsample for s in spacing)
    if show_ref:
        r = ds(reference).astype(np.float32)
        Xc, Yc, Zc = build_coords(r.shape, eff)
        vmin = np.nanpercentile(r, 5) if ref_threshold is None else float(ref_threshold)
        fig.add_trace(go.Volume(x=Xc.ravel(), y=Yc.ravel(), z=Zc.ravel(), value=r.ravel(), isomin=vmin,
                                isomax=np.nanpercentile(r, 99.5), opacity=ref_opacity, surface_count=ref_surface_count,
                                colorscale='gray', showscale=False, name='RFP reference'))
    if show_roi:
        rd = ds(roi)
        Xc, Yc, Zc = build_coords(rd.shape, eff)
        for rid in np.unique(rd)[np.unique(rd) > 0]:
            k = int(rid) - 1
            name = labels[k] if k < len(labels) else f'ROI_{rid}'
            color = roi_color(name, k)
            fig.add_trace(go.Isosurface(x=Xc.ravel(), y=Yc.ravel(), z=Zc.ravel(), value=(rd == rid).astype(np.uint8).ravel(),
                                        isomin=0.5, isomax=0.5, surface_count=1, colorscale=[[0, color], [1, color]],
                                        showscale=False, opacity=roi_opacity, name=name,
                                        caps=dict(x_show=False, y_show=False, z_show=False)))
    fig.update_layout(scene=dict(xaxis_title='x (A-P, px)', yaxis_title='y (D-V, px)', zaxis_title='z (px, isotropic)',
                                 aspectmode='data'), legend=dict(itemsizing='constant'),
                      margin=dict(l=0, r=0, t=30, b=0), title='3-D ROI overlay')
    if out_html is None:
        ds_ = Dataset.from_path(target) if not isinstance(target, Dataset) else target
        out_html = os.path.join(fig_dir('viewers'), f'{ds_.name}_roi3d.html')
    fig.write_html(out_html, include_plotlyjs=True, full_html=True)
    print(f'saved {out_html}')
    return fig
