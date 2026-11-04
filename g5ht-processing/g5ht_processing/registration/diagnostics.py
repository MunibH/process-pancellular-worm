"""Visual registration diagnostics (matplotlib, Agg-safe).

Volumes are (Z, Y, X) RFP arrays in the straightened frame (Y = 200 across the body, X = 500 along
it). Views: XY = max projection over z, XZ = max projection over y (side view), YZ = max over an
x-window (cross-section). Z is displayed stretched by the voxel aspect ratio.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..common.metrics import local_ncc_map  # noqa: E402


def _norm(v, lo=None, hi=None):
    lo = np.percentile(v, 1) if lo is None else lo
    hi = np.percentile(v, 99.7) if hi is None else hi
    return np.clip((v - lo) / (hi - lo + 1e-6), 0, 1)


def _views(vol, x_win=None):
    """Return the (XY, XZ, YZ) max projections of a (Z, Y, X) volume."""
    nx = vol.shape[2]
    x_win = x_win or (int(nx * 0.15), int(nx * 0.25))  # head/nerve-ring region by default
    return vol.max(0), vol.max(1), vol[:, :, x_win[0]:x_win[1]].max(2)


def _show(ax, img, title=None, aspect=1.0, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, aspect=aspect, interpolation="nearest", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def multiplanar(fixed, moving, registered: dict, path, z_aspect=1.4, title=""):
    """Rows: fixed, moving, each registered result; columns: XY, XZ, YZ projections.

    Args:
        fixed, moving: (Z, Y, X) RFP volumes.
        registered: ``{label: (Z, Y, X) volume}`` for one or more methods.
    """
    rows = [("fixed", fixed), ("moving (warped)", moving)] + list(registered.items())
    lo, hi = np.percentile(fixed, 1), np.percentile(fixed, 99.7)
    fig, axs = plt.subplots(len(rows), 3, figsize=(15, 1.9 * len(rows) + 0.6),
                            gridspec_kw={"width_ratios": [500, 500, 200 * 1.0]})
    for r, (lab, v) in enumerate(rows):
        xy, xz, yz = _views(v)
        _show(axs[r, 0], _norm(xy, lo, hi), f"{lab}  XY (max z)")
        _show(axs[r, 1], _norm(xz, lo, hi), "XZ (max y)", aspect=z_aspect)
        _show(axs[r, 2], _norm(yz, lo, hi), "YZ (head x-window)", aspect=z_aspect)
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def overlays(fixed, moving, registered: dict, path, z_aspect=1.4, title="", mask_yx=None):
    """Red = fixed, green = moving/registered (yellow where aligned) for XY and XZ projections.

    ``mask_yx``: the fixed worm mask, drawn as a cyan contour on the XY views (signal outside it
    is registration that does not obey the mask).
    """
    items = [("before (warped)", moving)] + list(registered.items())
    lo, hi = np.percentile(fixed, 1), np.percentile(fixed, 99.7)
    fxy, fxz, _ = _views(fixed)
    fig, axs = plt.subplots(len(items), 2, figsize=(15, 1.9 * len(items) + 0.6),
                            gridspec_kw={"width_ratios": [1, 1]})
    axs = np.atleast_2d(axs)
    for r, (lab, v) in enumerate(items):
        mxy, mxz, _ = _views(v)
        for c, (f, mv, a) in enumerate([(fxy, mxy, 1.0), (fxz, mxz, z_aspect)]):
            rgb = np.dstack([_norm(f, lo, hi), _norm(mv, lo, hi), np.zeros_like(f)])
            _show(axs[r, c], rgb, f"{lab}  {'XY' if c == 0 else 'XZ'}  (R=fixed, G=moving)", aspect=a)
            if c == 0 and mask_yx is not None:
                axs[r, c].contour(mask_yx.astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def residuals(fixed, moving, registered: dict, mask_zyx, path, z_slice=None, title=""):
    """Per method: |difference| map (mid z-slice) and local-NCC map (blue = aligned, red = misaligned;
    flat, textureless tissue is red by construction and excluded from the lncc metrics)."""
    items = [("before (warped)", moving)] + list(registered.items())
    z = fixed.shape[0] // 2 if z_slice is None else z_slice
    scale = np.percentile(fixed[mask_zyx], 99)
    fig, axs = plt.subplots(len(items), 2, figsize=(15, 1.9 * len(items) + 0.6))
    axs = np.atleast_2d(axs)
    for r, (lab, v) in enumerate(items):
        d = np.abs(v[z] - fixed[z]) / scale * mask_zyx[z]
        _show(axs[r, 0], d, f"{lab}  |moving - fixed| / p99 (z={z})", cmap="magma", vmin=0, vmax=0.6)
        ln = local_ncc_map(v, fixed)[z]
        ln = np.where(mask_zyx[z], ln, np.nan)
        _show(axs[r, 1], ln, f"{lab}  local NCC (z={z}; blue = aligned)", cmap="RdYlBu", vmin=-0.5, vmax=1)
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def deformation(det_j: dict, disp: dict, mask_zyx, path, z_slice=None, step=10, title=""):
    """Per method: deformed grid (mid z, in-plane displacement) + Jacobian-determinant map.

    Folding (det <= 0) is drawn in black on the Jacobian map.
    """
    labels = list(det_j)
    z = mask_zyx.shape[0] // 2 if z_slice is None else z_slice
    fig, axs = plt.subplots(len(labels), 2, figsize=(15, 2.1 * len(labels) + 0.6))
    axs = np.atleast_2d(axs)
    for r, lab in enumerate(labels):
        u = disp[lab][z]  # (Y, X, 3) = (dx, dy, dz) in voxels
        ny, nx = u.shape[:2]
        ys, xs = np.arange(0, ny, 2), np.arange(0, nx, 2)
        ax = axs[r, 0]
        ax.imshow(mask_zyx[z], cmap="Greys", alpha=0.25, aspect=1)
        for y0 in range(0, ny, step):
            ax.plot(xs + u[y0, xs, 0], y0 + u[y0, xs, 1], lw=0.5, c="tab:blue")
        for x0 in range(0, nx, step):
            ax.plot(x0 + u[ys, x0, 0], ys + u[ys, x0, 1], lw=0.5, c="tab:blue")
        ax.set_xlim(0, nx); ax.set_ylim(ny, 0); ax.set_xticks([]); ax.set_yticks([])
        mag = np.linalg.norm(u, axis=-1)[mask_zyx[z]]
        ax.set_title(f"{lab}: deformed grid z={z} (|u| mean {mag.mean():.1f}, max {mag.max():.1f} vox)", fontsize=9)
        j = det_j[lab][z]
        cm = plt.get_cmap("PuOr").copy(); cm.set_bad("0.85")  # outside the worm: light gray
        im = axs[r, 1].imshow(np.ma.masked_where(~mask_zyx[z], j), cmap=cm, vmin=0.5, vmax=1.5)
        fold = np.where((j <= 0) & mask_zyx[z], 0.0, np.nan)  # folding: black
        axs[r, 1].imshow(fold, cmap="gray", vmin=0, vmax=1)
        axs[r, 1].set_xticks([]); axs[r, 1].set_yticks([])
        fold = float((det_j[lab][mask_zyx] <= 0).mean() * 100)
        axs[r, 1].set_title(f"{lab}: det(J) z={z} (folding in worm: {fold:.3f}% of voxels, black)", fontsize=9)
        fig.colorbar(im, ax=axs[r, 1], fraction=0.015)
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def mask_looseness_plot(loose, path, title=""):
    """Per frame: fraction of worm signal outside the mask and of mask without signal.

    Args:
        loose: DataFrame with ``frame, which (fixed|moving), signal_outside, mask_empty``.
    """
    d = loose.sort_values("frame")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["signal_outside"], 0.4, label="worm signal outside mask")
    ax.bar(x + 0.2, d["mask_empty"], 0.4, label="mask area without signal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}{'*' if w == 'fixed' else ''}" for f, w in zip(d["frame"], d["which"])],
                       rotation=90, fontsize=7)
    ax.set_xlabel("frame (* = fixed)")
    ax.set_ylabel("fraction")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    return _save(fig, path)


def summary_boxplots(df, metrics, path, order=None, title=""):
    """Box plots of per-frame ``metrics`` grouped by ``method`` (a pandas DataFrame)."""
    order = order or list(dict.fromkeys(df["method"]))
    n = len(metrics)
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 4.2 + 0.08 * max(map(len, order))))
    for ax, met in zip(np.atleast_1d(axs), metrics):
        data = [df.loc[df["method"] == m, met].dropna().values for m in order]
        ax.boxplot(data, showfliers=True, widths=0.6)
        ax.set_xticks(range(1, len(order) + 1), order, rotation=70, fontsize=7)
        ax.set_title(met, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def paired_improvement(df, metric, ref, path, title=""):
    """Per-frame ``metric`` difference of every method vs method ``ref`` (positive = better).

    Horizontal box plots sorted by median improvement, so many methods stay readable.
    """
    piv = df.pivot_table(index="frame", columns="method", values=metric)
    d = piv.sub(piv[ref], axis=0).drop(columns=[ref])
    d = d[d.median().sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 0.28 * d.shape[1] + 1.2))
    ax.axvline(0, c="k", lw=0.8)
    ax.boxplot([d[c].dropna() for c in d.columns], positions=range(d.shape[1]), vert=False, widths=0.6,
               showfliers=False)
    for k, col in enumerate(d.columns):
        ax.scatter(d[col], np.full(len(d), k) + np.random.uniform(-0.15, 0.15, len(d)), s=6, alpha=0.6)
    ax.set_yticks(range(d.shape[1]), d.columns, fontsize=7)
    ax.set_xlabel(f"{metric} - {metric}[{ref}]  (per frame)")
    ax.set_title(title or f"per-frame change in {metric} vs {ref}", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)
