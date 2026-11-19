"""Interactive frame picker for a notebook (ipywidgets): scrub a recording, add frames.

    pk = FramePicker("date-..._worm005", weights=paths.FINETUNED_WEIGHTS,
                     jump_frames=hard_frames)        # optional: frames to step through
    pk                                               # displays the widget
    pk.frames                                        # sorted selection -> extract_frames

Frames are read one at a time from the .h5 (one chunk per frame). With `weights`, the
current model's cleaned mask is drawn on top, so failure cases are easy to spot.
Frames already extracted/labelled are marked so they are not picked twice.
"""
import cv2
import h5py
import numpy as np

from .metrics import clean_mask
from .model import load_unet, pick_device, predict_proba
from .paths import h5_for_dataset

ORANGE_BGR = (52, 104, 235)     # #eb6834
BLUE_BGR = (214, 120, 42)       # #2a78d6


class FramePicker:
    def __init__(self, dataset, h5_path=None, weights=None, selected=(), existing=(),
                 jump_frames=(), scale=0.75, device=None, threshold=0.5):
        import ipywidgets as W
        self.dataset = dataset
        self.h5 = h5py.File(h5_path or h5_for_dataset(dataset), "r")
        self.ds = self.h5["img_nir"]
        self.n = int(self.ds.shape[0])
        self.selected = set(int(f) for f in selected)
        self.existing = set(int(f) for f in existing)
        self.jump = sorted(set(int(f) for f in jump_frames))
        self.scale, self.threshold = scale, threshold
        self.model = None
        if weights:
            self.device = pick_device(device)
            self.model = load_unet(weights, self.device)

        self.slider = W.IntSlider(0, 0, self.n - 1, description="frame",
                                  continuous_update=False, layout=W.Layout(width="70%"))
        self.box = W.BoundedIntText(0, min=0, max=self.n - 1, layout=W.Layout(width="90px"))
        W.jslink((self.slider, "value"), (self.box, "value"))
        self.img = W.Image(format="png")
        self.info = W.HTML()
        self.sel_txt = W.Textarea(layout=W.Layout(width="100%", height="60px"), disabled=True)
        self.overlay = W.Checkbox(value=self.model is not None, description="model mask",
                                  disabled=self.model is None, indent=False)

        def btn(label, cb, style=""):
            b = W.Button(description=label, button_style=style, layout=W.Layout(width="auto"))
            b.on_click(lambda _: cb())
            return b
        step = lambda k: lambda: self._goto(self.slider.value + k)   # noqa: E731
        nav = [btn("-100", step(-100)), btn("-10", step(-10)), btn("-1", step(-1)),
               btn("+1", step(1)), btn("+10", step(10)), btn("+100", step(100))]
        if self.jump:
            nav += [btn("< prev flagged", lambda: self._jump(-1)),
                    btn("next flagged >", lambda: self._jump(1))]
        acts = [btn("add frame", self._add, "success"), btn("remove", self._remove, "warning"),
                btn("clear all", self._clear, "danger"), self.overlay]
        self.slider.observe(lambda _: self._render(), "value")
        self.overlay.observe(lambda _: self._render(), "value")
        self.widget = W.VBox([W.HBox([self.slider, self.box]), W.HBox(nav), W.HBox(acts),
                              self.info, self.img, W.HTML("<b>selected</b>"), self.sel_txt])
        self._render()

    # ------------------------------------------------------------------ actions
    @property
    def frames(self):
        return sorted(self.selected)

    def _goto(self, i):
        self.slider.value = int(np.clip(i, 0, self.n - 1))

    def _jump(self, direction):
        cur = self.slider.value
        cand = [f for f in self.jump if (f > cur if direction > 0 else f < cur)]
        if cand:
            self._goto(cand[0] if direction > 0 else cand[-1])

    def _add(self):
        self.selected.add(self.slider.value); self._render()

    def _remove(self):
        self.selected.discard(self.slider.value); self._render()

    def _clear(self):
        self.selected.clear(); self._render()

    # ------------------------------------------------------------------ drawing
    def _render(self):
        i = self.slider.value
        frame = np.asarray(self.ds[i], dtype=np.uint8)
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        extra = ""
        if self.model is not None and self.overlay.value:
            m = clean_mask(predict_proba(self.model, frame, self.device) > self.threshold)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(bgr, cs, -1, ORANGE_BGR, 2)
            extra = f" | mask area {int(m.sum())} px"
        if self.scale != 1:
            bgr = cv2.resize(bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.img.value = cv2.imencode(".png", bgr)[1].tobytes()
        tags = []
        if i in self.selected:
            tags.append("<span style='color:#1baf7a'><b>SELECTED</b></span>")
        if i in self.existing:
            tags.append("<span style='color:#eb6834'>already extracted/labelled</span>")
        if i in self.jump:
            tags.append("flagged")
        self.info.value = (f"<b>{self.dataset}</b> frame {i} / {self.n - 1}{extra} "
                           + " ".join(tags))
        self.sel_txt.value = f"{len(self.selected)} frames: " + ", ".join(map(str, self.frames))

    def _ipython_display_(self):
        from IPython.display import display
        display(self.widget)

    def close(self):
        self.h5.close()
