"""Plots and an interactive browser for shear correction.

What shear looks like: in the XY MIP, nuclei smear or double; in XZ / YZ side views (z stretched
by 3x to physical scale) each nucleus should be a compact blob spanning a few planes -- with shear
it becomes a tilted streak or a staircase; and in a two-plane overlay (plane z magenta, z+1 green)
aligned planes look white/grey where they share structure, misaligned ones show colour fringes.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .io import RFP, XY_PIXEL_UM, Z_RATIO


def _norm(a, lo=1, hi=99.7, gamma=0.6, ref=None):
    ref = a if ref is None else ref
    l, h = np.percentile(ref, [lo, hi])
    return np.clip((a - l) / max(h - l, 1e-6), 0, 1) ** gamma


def overlay(a, b, ref=None):
    """RGB: ``a`` magenta, ``b`` green (white where equal)."""
    A, B = _norm(a, ref=ref), _norm(b, ref=ref)
    return np.dstack([A, B, A])


def side_views(stack, channel=RFP, y=None, x=None, slab=12):
    """XZ (max over y in [y-slab, y+slab]) and YZ (max over x) projections, plus the XY MIP."""
    v = stack[:, channel]
    mip = v.max(0)
    if y is None or x is None:
        m = np.maximum(mip - np.percentile(mip, 50), 0)
        yy, xx = np.indices(m.shape)
        y = int((yy * m).sum() / max(m.sum(), 1)) if y is None else y
        x = int((xx * m).sum() / max(m.sum(), 1)) if x is None else x
    xz = v[:, max(y - slab, 0):y + slab + 1, :].max(1)       # (Z, W)
    yz = v[:, :, max(x - slab, 0):x + slab + 1].max(2)       # (Z, H)
    return mip, xz, yz, (y, x)


def show_volume(stack, channel=RFP, title="", y=None, x=None, slab=12, z=None, axes=None, ref=None, crop=None):
    """One row: XY MIP | XZ slab | YZ slab | overlay of planes z, z+1."""
    mip, xz, yz, (y, x) = side_views(stack, channel, y, x, slab)
    z = len(stack) // 2 if z is None else z
    if axes is None:
        fig, axes = plt.subplots(1, 4, figsize=(17, 4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    ref = mip if ref is None else ref
    a0, a1, a2, a3 = axes
    a0.imshow(_norm(mip, ref=ref), cmap="magma")
    a0.axhline(y, color="c", lw=0.6, alpha=0.6)
    a0.axvline(x, color="y", lw=0.6, alpha=0.6)
    a0.set_title(f"{title}  XY MIP".strip(), fontsize=9)
    a1.imshow(_norm(xz, ref=ref), cmap="magma", aspect=Z_RATIO, interpolation="nearest")
    a1.set_title(f"XZ slab y={y}±{slab} (z×{Z_RATIO:.0f})", fontsize=9)
    a1.set_ylabel("plane z (time →)")
    a2.imshow(_norm(yz, ref=ref), cmap="magma", aspect=Z_RATIO, interpolation="nearest")
    a2.set_title(f"YZ slab x={x}±{slab}", fontsize=9)
    zz = min(z, len(stack) - 2)
    a3.imshow(overlay(stack[zz, channel], stack[zz + 1, channel], ref=ref))
    a3.set_title(f"plane {zz} (magenta) vs {zz + 1} (green)", fontsize=9)
    if crop is not None:
        (y0, y1), (x0, x1) = crop
        for a in (a0, a3):
            a.set_xlim(x0, x1)
            a.set_ylim(y1, y0)
        a1.set_xlim(x0, x1)
        a2.set_xlim(y0, y1)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    return axes


def compare_volumes(stacks: dict, channel=RFP, y=None, x=None, slab=12, z=None, crop=None, row_h=3.6):
    """Rows = entries of ``stacks`` ({label: (Z, C, H, W) or ShearResult}); same display range for all."""
    st = {k: (v.corrected if hasattr(v, "corrected") else v) for k, v in stacks.items()}
    first = next(iter(st.values()))
    _, _, _, (y, x) = side_views(first, channel, y, x, slab)
    ref = first[:, channel].max(0)
    fig, axes = plt.subplots(len(st), 4, figsize=(17, row_h * len(st)), squeeze=False)
    for row, (k, v) in zip(axes, st.items()):
        show_volume(v, channel, k, y=y, x=x, slab=slab, z=z, axes=row, ref=ref, crop=crop)
        row[0].set_ylabel(k, fontsize=10)
    fig.tight_layout()
    return fig


def plot_trajectories(results: dict, times=None, ax=None):
    """Applied shift (y, x) and rotation per plane for each method (motion of the worm = -shift)."""
    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.2))
    for name, r in results.items():
        if r.params is None:
            continue
        t = np.arange(len(r.params)) if times is None else np.asarray(times) * 1000
        p = r.params - r.params.mean(0)
        ax[0].plot(t, p[:, 1] * XY_PIXEL_UM, label=name)
        ax[1].plot(t, p[:, 2] * XY_PIXEL_UM, label=name)
        ax[2].plot(t, np.degrees(p[:, 0]), label=name)
    for a, lab in zip(ax, ["shift y (µm)", "shift x (µm)", "rotation (deg)"]):
        a.set_ylabel(lab)
        a.set_xlabel("plane" if times is None else "time in volume (ms)")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, ncol=2)
    plt.tight_layout()
    return ax


def plot_adjacent_ncc(results: dict, raw=None, channel=RFP, ax=None):
    from .metrics import adjacent_ncc

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3))
    if raw is not None:
        ax.plot(adjacent_ncc(raw, channel), "k--", label="raw")
    for name, r in results.items():
        ax.plot(adjacent_ncc(r.corrected, channel), label=name)
    ax.set_xlabel("plane z (pair z, z+1)")
    ax.set_ylabel("NCC")
    ax.set_title("adjacent-plane similarity (higher = better aligned)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    return ax


def plot_field(result, z=None, raw=None, channel=RFP, every=4, ax=None, scale=1.0):
    """Quiver of a non-rigid result's field minus its global part at plane ``z``."""
    from .transforms import rigid_to_field

    if result.field is None:
        raise ValueError("result has no field")
    nz = len(result.field)
    z = nz // 2 if z is None else z
    s = result.field_stride
    f = result.field[z]
    h, w = f.shape[1] * s, f.shape[2] * s
    g = rigid_to_field(result.params[z], result.center, h, w, s)
    r = f - g
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if raw is not None:
        ax.imshow(_norm(raw[:, channel].max(0)), cmap="gray")
    yy, xx = np.mgrid[0:f.shape[1]:every, 0:f.shape[2]:every]
    ax.quiver(xx * s, yy * s, r[1, ::every, ::every], -r[0, ::every, ::every], color="c", angles="xy",
              scale_units="xy", scale=1 / scale / 4)
    ax.set_title(f"{result.method}: local shift beyond global, plane {z} (×4)")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_scan(df, ax=None, thresh=None):
    """Raw motion and pipeline residual per volume from :func:`shearval.scan.scan`."""
    if ax is None:
        _, ax = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True)
    ax[0].plot(df.index, df["raw_range_um"], ".-", label="raw: shear range in volume (µm)")
    if "pipe_residual_um" in df:
        ax[0].plot(df.index, df["pipe_residual_um"], ".-", label="pipeline output: residual range (µm)")
    if thresh is not None:
        ax[0].axhline(thresh, color="r", ls=":", lw=1)
    ax[0].set_ylabel("µm")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(df.index, df["raw_adj_ncc"], ".-", label="raw adjacent NCC")
    if "pipe_adj_ncc" in df:
        ax[1].plot(df.index, df["pipe_adj_ncc"], ".-", label="pipeline adjacent NCC")
    ax[1].set_xlabel("volume")
    ax[1].set_ylabel("NCC")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    return ax


def plot_benchmark(df, ax=None):
    """Box/strip of synthetic error per method and amplitude."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    methods = list(dict.fromkeys(df["method"]))
    amps = sorted(df["amp_px"].unique())
    width = 0.8 / len(amps)
    for k, a in enumerate(amps):
        d = df[df.amp_px == a]
        vals = [d[d.method == m]["err_um"].values for m in methods]
        pos = np.arange(len(methods)) + (k - (len(amps) - 1) / 2) * width
        bp = ax.boxplot(vals, positions=pos, widths=width * 0.9, patch_artist=True, showfliers=False)
        col = plt.cm.viridis(k / max(len(amps) - 1, 1))
        for b in bp["boxes"]:
            b.set_facecolor(col)
            b.set_alpha(0.5)
        for i, v in enumerate(vals):
            ax.plot(np.full(len(v), pos[i]), v, "o", color=col, ms=3)
        ax.plot([], [], "s", color=col, label=f"peak motion {a * XY_PIXEL_UM:.1f} µm")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=30)
    ax.set_ylabel("residual error RMS (µm)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    ax.set_title("synthetic shear: error after correction (lower is better; 'none' = uncorrected)")
    return ax


class Browser:
    """Interactive viewer: pick volume, methods, plane and slab position; results are cached.

    ``Browser(rec).show()`` in a notebook. Source ``raw`` is the nd2; ``pipeline`` is read from
    ``shear_corrected/`` (not recomputed) when present.
    """

    def __init__(self, rec, methods=("pc_ls", "patch_ls"), method_kw=None, max_cache=6):
        self.rec = rec
        self.methods = list(methods)
        self.method_kw = method_kw or {}
        self.cache = {}
        self.max_cache = max_cache

    def results(self, index, names):
        from .methods import run_method
        from .transforms import ShearResult

        if index not in self.cache:
            if len(self.cache) >= self.max_cache:
                self.cache.pop(next(iter(self.cache)))
            self.cache[index] = {"raw": self.rec.raw(index)}
            p = self.rec.pipeline(index)
            if p is not None:
                self.cache[index]["pipeline (disk)"] = ShearResult("pipeline (disk)", p, None, (0, 0))
        c = self.cache[index]
        for n in names:
            if n not in c:
                c[n] = run_method(n, c["raw"], **self.method_kw.get(n, {}))
        return c

    def show(self, index=0):
        import ipywidgets as W
        from IPython.display import display

        from .methods import list_methods

        h, w = self.rec.shape[2:]
        vol = W.BoundedIntText(value=index, min=0, max=self.rec.n_volumes - 1, description="volume")
        meth = W.SelectMultiple(options=list_methods(), value=tuple(self.methods), rows=6, description="methods")
        disk = W.Checkbox(value=True, description="pipeline output (disk)")
        z = W.IntSlider(value=self.rec.shape[0] // 2, min=0, max=self.rec.shape[0] - 2, description="plane z")
        yy = W.IntSlider(value=-1, min=-1, max=h - 1, description="XZ y (-1 auto)")
        xx = W.IntSlider(value=-1, min=-1, max=w - 1, description="YZ x (-1 auto)")
        slab = W.IntSlider(value=12, min=0, max=60, description="slab ±px")
        zoom = W.Checkbox(value=False, description="zoom to worm")
        traj = W.Checkbox(value=True, description="trajectories + metrics")
        go = W.Button(description="render", button_style="primary")
        out = W.Output()

        def render(*_):
            from .metrics import compare

            out.clear_output(wait=True)
            with out:
                print("computing ...", flush=True)
                c = self.results(vol.value, meth.value)
                show = {"raw": c["raw"]}
                if disk.value and "pipeline (disk)" in c:
                    show["pipeline (disk)"] = c["pipeline (disk)"]
                show.update({n: c[n] for n in meth.value})
                crop = None
                if zoom.value:
                    mip = c["raw"][:, RFP].max(0)
                    ys, xs = np.nonzero(mip > 0.2 * np.percentile(mip, 99.5))
                    crop = ((max(ys.min() - 20, 0), min(ys.max() + 20, h)), (max(xs.min() - 20, 0), min(xs.max() + 20, w)))
                out.clear_output(wait=True)
                compare_volumes(show, y=None if yy.value < 0 else yy.value, x=None if xx.value < 0 else xx.value,
                                slab=slab.value, z=z.value, crop=crop)
                plt.show()
                if traj.value:
                    res = {k: v for k, v in show.items() if k != "raw" and getattr(v, "params", None) is not None}
                    if res:
                        plot_trajectories(res, self.rec.plane_times())
                        plt.show()
                    from .transforms import ShearResult

                    rows = {k: (v if isinstance(v, ShearResult) else ShearResult(k, v, None, (0, 0)))
                            for k, v in show.items()}
                    display(compare(rows).round(3))

        go.on_click(render)
        display(W.VBox([W.HBox([W.VBox([vol, disk, zoom, traj, go]), meth, W.VBox([z, yy, xx, slab])]), out]))
        render()
