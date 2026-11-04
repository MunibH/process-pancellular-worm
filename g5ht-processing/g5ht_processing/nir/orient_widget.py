"""ipywidgets + ipympl scrubber to review NIR spline orientation against the DLC points.

Usage in a notebook (``%matplotlib widget``)::

    from g5ht_processing.common import Dataset
    from g5ht_processing.nir.orient_widget import OrientationChecker
    w = OrientationChecker(Dataset.from_path(nd2))

Blue dot = spline head (index 0), red = tail, yellow star = DLC nose, magenta triangle = DLC
grinder. Mark frames to flip, then **Save** writes ``nir/orient_manual.csv``; apply it with
``g5ht nir flip --nd2 <nd2>``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .orient_check import CHECK_CSV, MANUAL_CSV
from .params import Params


class OrientationChecker:
    def __init__(self, ds, downsample=1):
        import matplotlib.pyplot as plt
        import ipywidgets as widgets
        from IPython.display import display

        from .rez import load_rez_h5
        from .video import NirVideo

        self.ds = ds
        self.nir_dir = ds.nir_dir
        self.rez = load_rez_h5(os.path.join(self.nir_dir, "nir_rez.h5"), load_per_frame=True)
        self.splines = self.rez["splines"]
        self.pf = np.asarray(self.rez["pos_feature"], float)
        self.n = len(self.splines)
        self.video = NirVideo(ds.nir_h5, downsample=downsample) if os.path.exists(ds.nir_h5) else None
        self.ds_factor = downsample
        self.to_flip: set[int] = set()
        self.flagged = []
        csv = os.path.join(self.nir_dir, CHECK_CSV)
        if os.path.exists(csv):
            df = pd.read_csv(csv)
            col = "suggested_flip" if "suggested_flip" in df else "applied_flip"
            self.flagged = sorted(df.loc[df[col].astype(bool), "frame"].astype(int).tolist())
            self.votes = df
        else:
            self.votes = None
        manual = os.path.join(self.nir_dir, MANUAL_CSV)
        if os.path.exists(manual):
            from .orient_check import read_manual_csv

            self.to_flip = set(int(k) for k in read_manual_csv(manual))

        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.fig.canvas.header_visible = False
        self.slider = widgets.IntSlider(value=0, min=0, max=self.n - 1, description="Frame",
                                        layout=widgets.Layout(width="600px"), continuous_update=False)
        self.slider.observe(lambda c: self._draw(c["new"]), names="value")
        b = lambda d, **kw: widgets.Button(description=d, layout=widgets.Layout(width="150px"), **kw)
        self.btn_prev, self.btn_next = b("◀ −1"), b("+1 ▶")
        self.btn_prev10, self.btn_next10 = b("◀◀ −10"), b("+10 ▶▶")
        self.btn_flag_prev, self.btn_flag_next = b("◀ prev flagged", button_style="warning"), b("next flagged ▶", button_style="warning")
        self.btn_flip = b("flip this frame", button_style="danger")
        self.btn_flip_run = b("flip to next flagged", button_style="danger")
        self.btn_unflip = b("unmark frame")
        self.btn_save = b("Save orient_manual.csv", button_style="success", icon="save")
        self.btn_prev.on_click(lambda _: self._step(-1)); self.btn_next.on_click(lambda _: self._step(1))
        self.btn_prev10.on_click(lambda _: self._step(-10)); self.btn_next10.on_click(lambda _: self._step(10))
        self.btn_flag_prev.on_click(lambda _: self._jump(-1)); self.btn_flag_next.on_click(lambda _: self._jump(1))
        self.btn_flip.on_click(lambda _: self._mark([self.slider.value]))
        self.btn_flip_run.on_click(lambda _: self._mark_run())
        self.btn_unflip.on_click(lambda _: self._unmark())
        self.btn_save.on_click(lambda _: self.save())
        self.info = widgets.HTML()
        self.ui = widgets.VBox([self.slider,
                                widgets.HBox([self.btn_prev10, self.btn_prev, self.btn_next, self.btn_next10,
                                              self.btn_flag_prev, self.btn_flag_next]),
                                widgets.HBox([self.btn_flip, self.btn_flip_run, self.btn_unflip, self.btn_save]),
                                self.info])
        display(self.ui)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self._draw(0)

    # ---- navigation ----
    def _step(self, d):
        self.slider.value = int(np.clip(self.slider.value + d, 0, self.n - 1))

    def _jump(self, d):
        if not self.flagged:
            return
        cur = self.slider.value
        c = [f for f in self.flagged if (f > cur if d > 0 else f < cur)]
        self.slider.value = (c[0] if d > 0 else c[-1]) if c else (self.flagged[0] if d > 0 else self.flagged[-1])

    def _on_scroll(self, event):
        if event.inaxes is self.ax:
            self._step(-int(event.step))

    # ---- marking ----
    def _mark(self, frames):
        self.to_flip.update(int(f) for f in frames)
        self._draw(self.slider.value)

    def _mark_run(self):
        cur = self.slider.value
        nxt = [f for f in self.flagged if f > cur]
        end = nxt[0] if nxt else self.n
        self._mark(range(cur, end))

    def _unmark(self):
        self.to_flip.discard(self.slider.value)
        self._draw(self.slider.value)

    def save(self):
        path = os.path.join(self.nir_dir, MANUAL_CSV)
        pd.DataFrame({"frame": sorted(self.to_flip), "flip": 1}).to_csv(path, index=False)
        self.info.value = f"saved {len(self.to_flip)} frame(s) to {path}; apply with: g5ht nir flip --nd2 {self.ds.nd2}"

    # ---- drawing ----
    def _draw(self, k):
        ax = self.ax
        ax.clear()
        f = self.ds_factor
        if self.video is not None:
            ax.imshow(self.video.frame(k), cmap="gray", vmin=self.video.clim[0], vmax=self.video.clim[1],
                      extent=(-0.5, self.video.frame(k).shape[1] * f - 0.5, self.video.frame(k).shape[0] * f - 0.5, -0.5))
        spl = self.splines[k]
        marked = k in self.to_flip
        if spl is not None:
            s = spl[::-1] if marked else spl
            ax.plot(s[:, 1], s[:, 0], "-", color="lime", lw=1.5)
            ax.plot(s[0, 1], s[0, 0], "o", color="dodgerblue", ms=8, label="spline head" + (" (after flip)" if marked else ""))
            ax.plot(s[-1, 1], s[-1, 0], "o", color="red", ms=8, label="spline tail")
        pf = self.pf[k]
        ax.plot(pf[0, 0], pf[1, 0], "y*", ms=14, mec="k", label=f"DLC nose ({pf[2, 0]:.2f})")
        ax.plot(pf[0, 2], pf[1, 2], "m^", ms=9, mec="k", label=f"DLC grinder ({pf[2, 2]:.2f})")
        ax.legend(loc="upper right", fontsize=8)
        tags = []
        if k in self.flagged:
            tags.append("⚑ flagged by orient-check")
        if marked:
            tags.append("MARKED TO FLIP")
        vote = ""
        if self.votes is not None and k < len(self.votes):
            vote = f"  vote {self.votes['vote'].iloc[k]:+.1f}"
        ax.set_title(f"frame {k}/{self.n - 1}{vote}  {'  '.join(tags)}", color="#c00000" if tags else "k")
        ax.set_xticks([]); ax.set_yticks([])
        self.fig.canvas.draw_idle()
        self.info.value = (f"{len(self.flagged)} flagged frame(s); {len(self.to_flip)} marked to flip"
                           + (f": {sorted(self.to_flip)[:30]}{'…' if len(self.to_flip) > 30 else ''}" if self.to_flip else ""))
