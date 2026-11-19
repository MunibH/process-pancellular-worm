"""Figures: overlays of centerlines on masks / RFP MIPs, galleries, ECDFs, synthetic benchmark plots,
parameter-sweep heatmaps and an ipywidgets frame browser. Every function returns the figure."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import curves
from .io import CACHE_DIR
from .methods import list_methods, run_method, run_methods

FIG_DIR = CACHE_DIR / "figs"
COLORS = {"m0_baseline": "#d62728", "m1_diameter": "#ff7f0e", "m2_march": "#bcbd22", "m3_geotip": "#2ca02c",
          "m4_collar": "#17becf", "m5_relax": "#1f77b4", "m6a_splprep": "#9467bd", "m6b_angle": "#e377c2",
          "m7_geodesic": "#8c564b"}


def color(name):
    return COLORS.get(name, "tab:gray")


def save(fig, name, fig_dir=FIG_DIR, dpi=110):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, name if name.endswith(".png") else name + ".png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _bg(ax, label, rfp=None):
    if rfp is not None:
        lo, hi = np.percentile(rfp, [1, 99.7])
        ax.imshow(np.clip((rfp.astype(float) - lo) / max(hi - lo, 1), 0, 1) ** 0.5, cmap="gray", vmin=0, vmax=1)
        ax.contour(label.astype(float), [0.5], colors="#ffd54f", linewidths=0.6)
    else:
        ax.imshow(label, cmap="gray", vmin=0, vmax=2.5)
    ax.set_xticks([])
    ax.set_yticks([])


def overlay(ax, label, pts, rfp=None, nose=None, head_end=None, extrap=True, zoom=None, c="#00e5ff", lw=1.2,
            title=None, tip_proxy=None):
    """One frame: mask (or RFP + mask edge), the curve, its endpoints (head end filled green if known),
    the step-9 extrapolated head (dashed), a nose click (x) and a tip proxy (+)."""
    _bg(ax, label, rfp)
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) >= 2:
        ax.plot(pts[:, 1], pts[:, 0], "-", color=c, lw=lw)
        ax.plot(pts[0, 1], pts[0, 0], "o", color="lime" if head_end == 0 else "w", ms=4, mec="k", mew=0.5)
        ax.plot(pts[-1, 1], pts[-1, 0], "o", color="lime" if head_end == 1 else "w", ms=4, mec="k", mew=0.5)
        if extrap and head_end is not None:
            hf = pts if head_end == 0 else pts[::-1]
            ext = curves.extrapolate_head(hf)
            if ext is not None:
                ax.plot(ext[:, 1], ext[:, 0], "--", color="#ff5252", lw=1.0)
    if nose is not None:
        ax.plot(nose[1], nose[0], "x", color="#ffd54f", ms=7, mew=1.5)
    if tip_proxy is not None:
        ax.plot(tip_proxy[1], tip_proxy[0], "+", color="#ff5252", ms=8, mew=1.2)
    if zoom is not None:
        (y0, y1), (x0, x1) = zoom
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
    if title:
        ax.set_title(title, fontsize=8)


def _head_end(pts, head_pt):
    if head_pt is None or len(pts) < 2:
        return None
    return 0 if np.linalg.norm(pts[0] - head_pt) <= np.linalg.norm(pts[-1] - head_pt) else 1


def compare_frame(ds, i, methods=None, method_kw=None, results=None, rfp=True, extrap=True, zoom=None, size=3.0):
    """One row of panels, one per method, for frame ``i`` (computed unless ``results`` is given)."""
    methods = list(methods or list_methods())
    label = ds.label(i)
    img = ds.rfp(i) if rfp else None
    res = results or run_methods(methods, label, method_kw)
    head_pt = ds.oriented_head(i)
    nose = ds.nose_click(i)
    fig, axes = plt.subplots(1, len(methods), figsize=(size * len(methods), size), squeeze=False)
    for ax, name in zip(axes[0], methods):
        r = res[name]
        P1 = curves.resample(r.pts, 1.0) if len(r.pts) > 1 else r.pts
        k = (curves.end_kink(P1, 10, 40, 0), curves.end_kink(P1, 10, 40, -1)) if len(P1) > 50 else (np.nan, np.nan)
        he = _head_end(r.pts, head_pt if head_pt is not None else nose)
        overlay(ax, label, r.pts, img, nose=nose, head_end=he, extrap=extrap, zoom=zoom, c=color(name),
                title=f"{name}\nkink=({k[0]:.0f},{k[1]:.0f})deg n={len(r.pts)} {1e3 * r.runtime_s:.0f}ms")
    fig.suptitle(f"{ds.name}  frame {i}", fontsize=9, y=1.02)
    fig.tight_layout()
    return fig


def ends_zoom(ds, i, methods=None, method_kw=None, results=None, half=60, size=2.6):
    """Zoomed crops (±half px) around both ends of every method's curve on frame ``i``: the mask
    edge over the EDT, with the curve samples drawn as points."""
    from scipy import ndimage
    methods = list(methods or list_methods())
    label = ds.label(i)
    res = results or run_methods(methods, label, method_kw)
    edt = ndimage.distance_transform_edt(label)
    H, W = label.shape
    fig, axes = plt.subplots(2, len(methods), figsize=(size * len(methods), 2 * size), squeeze=False)
    for c, name in enumerate(methods):
        p = res[name].pts
        for end in (0, 1):
            ax = axes[end, c]
            if len(p) < 2:
                ax.set_axis_off()
                continue
            e = p[0] if end == 0 else p[-1]
            y0 = int(min(max(e[0] - half, 0), H - 2 * half))
            x0 = int(min(max(e[1] - half, 0), W - 2 * half))
            ax.imshow(edt[y0:y0 + 2 * half, x0:x0 + 2 * half], cmap="magma",
                      extent=(x0 - 0.5, x0 + 2 * half - 0.5, y0 + 2 * half - 0.5, y0 - 0.5))
            ax.contour(np.arange(x0, x0 + 2 * half), np.arange(y0, y0 + 2 * half),
                       label[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(float), [0.5], colors="w", linewidths=0.6)
            ax.plot(p[:, 1], p[:, 0], ".-", color="cyan", ms=2, lw=0.8)
            ax.plot(e[1], e[0], "o", color="#ff5252", ms=4)
            ax.set_xlim(x0 - 0.5, x0 + 2 * half - 0.5)
            ax.set_ylim(y0 + 2 * half - 0.5, y0 - 0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            P1 = curves.resample(p, 1.0)
            ax.set_title(f"{name} end{end} kink10={curves.end_kink(P1, 10, 40, -1 if end else 0):.0f}", fontsize=7)
    fig.suptitle(f"{ds.name}  frame {i}  (EDT, mask edge, curve samples)", fontsize=9, y=1.0)
    fig.tight_layout()
    return fig


def gallery(ds, frames, curves_for, titles=None, ncols=4, rfp=True, size=3.0, extrap=True, head_for=None):
    """Grid of frames: ``curves_for(i) -> pts``; ``head_for(i) -> 0/1/None`` (optional)."""
    frames = list(frames)
    n = len(frames)
    nrows = int(np.ceil(n / ncols)) if n else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.set_axis_off()
            continue
        i = frames[k]
        pts = curves_for(i)
        he = head_for(i) if head_for else _head_end(np.asarray(pts, float).reshape(-1, 2), ds.oriented_head(i))
        overlay(ax, ds.label(i), pts, ds.rfp(i) if rfp else None, nose=ds.nose_click(i), head_end=he,
                extrap=extrap, title=titles[k] if titles else f"frame {i}")
    fig.tight_layout()
    return fig


def ecdf_grid(df, metrics, by="method", ncols=3, size=3.2, xlim=None, order=None):
    """ECDF of each metric, one line per group (NaNs dropped; the legend shows n per group)."""
    metrics = [m for m in metrics if m in df.columns]
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows * 0.85), squeeze=False)
    groups = order or list(dict.fromkeys(df[by]))
    for ax, m in zip(axes.flat, metrics):
        for g in groups:
            v = np.sort(df.loc[df[by] == g, m].dropna().to_numpy())
            if len(v) == 0:
                continue
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color(g), lw=1.2, label=f"{g} (n={len(v)})")
        ax.set_title(m, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        if xlim and m in xlim:
            ax.set_xlim(*xlim[m])
    for ax in axes.flat[len(metrics):]:
        ax.set_axis_off()
    axes.flat[0].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    return fig


def box_grid(df, metrics, by="method", ncols=3, size=3.2, order=None, showfliers=False):
    """Box plot of each metric per group."""
    metrics = [m for m in metrics if m in df.columns]
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows * 0.85), squeeze=False)
    groups = order or list(dict.fromkeys(df[by]))
    for ax, m in zip(axes.flat, metrics):
        data = [df.loc[df[by] == g, m].dropna().to_numpy() for g in groups]
        bp = ax.boxplot(data, showfliers=showfliers, patch_artist=True, widths=0.6)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(color(g))
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels(groups, rotation=60, fontsize=6, ha="right")
        ax.set_title(m, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes.flat[len(metrics):]:
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def plot_synthetic(bench, metrics=("tip_err_head", "tip_err_tail", "end_tangent_err_head", "end_tangent_err_tail",
                                   "mean_dist_head50", "mean_dist", "hausdorff", "length_ratio"), by="method", ncols=4):
    """Synthetic benchmark: box plots per method, one panel per error metric."""
    return box_grid(bench, metrics, by=by, ncols=ncols)


def synthetic_table(bench, metrics=("tip_err_head", "tip_err_tail", "end_tangent_err_head", "end_tangent_err_tail",
                                    "mean_dist_head50", "mean_dist", "hausdorff"), group=("clip", "noise")):
    """Median of each error per (condition, method)."""
    cols = [m for m in metrics if m in bench.columns]
    return bench.groupby([*group, "method"], sort=False)[cols].median().round(1)


def plot_worst_synthetic(bench, method, metric="tip_err_head", n=4, size=3.0):
    """The ``n`` worst synthetic worms of ``method`` by ``metric``, re-generated and overlaid."""
    from .synthetic import make_worm
    rows = bench[bench["method"] == method].sort_values(metric, ascending=False).head(n)
    fig, axes = plt.subplots(1, max(len(rows), 1), figsize=(size * max(len(rows), 1), size), squeeze=False)
    for ax, (_, r) in zip(axes[0], rows.iterrows()):
        tr = make_worm(int(r["seed"]), r["clip"], bool(r["noise"]))
        res = run_method(method, tr.mask)
        _bg(ax, tr.mask)
        ax.plot(tr.curve[:, 1], tr.curve[:, 0], "-", color="#ffd54f", lw=1, label="truth")
        if len(res.pts):
            ax.plot(res.pts[:, 1], res.pts[:, 0], "-", color=color(method), lw=1.2, label=method)
        ax.set_title(f"seed {int(r['seed'])} {r['clip']} noise={bool(r['noise'])}\n{metric}={r[metric]:.1f}", fontsize=8)
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    return fig


def plot_temporal(df, metric="temporal_rms", methods=None, size=(9, 3)):
    """Per-frame ``metric`` for one dataset, one line per method."""
    fig, ax = plt.subplots(figsize=size)
    for name in methods or list(dict.fromkeys(df["method"])):
        d = df[df["method"] == name].sort_values("frame")
        ax.plot(d["frame"], d[metric], "-", lw=0.8, color=color(name), label=name)
    ax.set_xlabel("frame")
    ax.set_ylabel(metric)
    ax.legend(fontsize=6, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_sweep(table, x, y, value, ax=None, fmt="{:.2f}", cmap="viridis_r", title=None):
    """Heatmap of ``value`` over a grid of two parameters (``table`` has columns x, y, value)."""
    piv = table.pivot_table(index=y, columns=x, values=value, aggfunc="mean")
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.2 * len(piv.columns) + 1.5, 0.8 * len(piv.index) + 1.2))
    else:
        fig = ax.figure
    im = ax.imshow(piv.to_numpy(), cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{c:g}" if isinstance(c, (int, float)) else str(c) for c in piv.columns], fontsize=7)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{r:g}" if isinstance(r, (int, float)) else str(r) for r in piv.index], fontsize=7)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    for (r, c), v in np.ndenumerate(piv.to_numpy()):
        if np.isfinite(v):
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=6, color="w")
    ax.set_title(title or value, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def runtime_table(df):
    """Median / p90 runtime per method and the projected minutes per 1200-frame dataset (1 core)."""
    g = df.groupby("method", sort=False)["runtime_s"]
    t = pd.DataFrame({"median_ms": 1e3 * g.median(), "p90_ms": 1e3 * g.quantile(0.9)})
    t["min_per_1200_frames"] = 1200 * g.median() / 60
    return t.round(1)


class Browser:
    """Interactive viewer: frame slider + method selection + overlay toggles. ``Browser(ds).show()``."""

    def __init__(self, ds, methods=("m0_baseline", "m4_collar", "m6a_splprep"), method_kw=None, max_cache=30):
        self.ds = ds
        self.methods = list(methods)
        self.method_kw = method_kw or {}
        self.cache = {}
        self.max_cache = max_cache

    def results(self, i, names):
        if i not in self.cache:
            if len(self.cache) >= self.max_cache:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = {}
        c = self.cache[i]
        label = self.ds.label(i)
        for n in names:
            if n not in c:
                c[n] = run_method(n, label, **self.method_kw.get(n, {}))
        return {n: c[n] for n in names}

    def show(self, i=0):
        import ipywidgets as W
        from IPython.display import display

        frame = W.IntSlider(value=i, min=0, max=self.ds.n_frames - 1, description="frame", continuous_update=False)
        meth = W.SelectMultiple(options=list_methods(), value=tuple(self.methods), rows=5, description="methods")
        rfp = W.Checkbox(value=True, description="RFP background")
        ext = W.Checkbox(value=True, description="step-9 extrapolation")
        zoom = W.Checkbox(value=False, description="zoom ends")
        out = W.Output()

        def draw(*_):
            with out:
                out.clear_output(wait=True)
                names = list(meth.value)
                res = self.results(frame.value, names)
                fig = compare_frame(self.ds, frame.value, names, results=res, rfp=rfp.value, extrap=ext.value)
                plt.show()
                if zoom.value:
                    plt.show(ends_zoom(self.ds, frame.value, names, results=res))
                plt.close("all")

        for w in (frame, meth, rfp, ext, zoom):
            w.observe(draw, "value")
        display(W.VBox([W.HBox([frame, rfp, ext, zoom]), meth, out]))
        draw()
