"""Label the food encounter in a notebook (``notebooks/label_encounter.ipynb``).

The encounter is the confocal volume at which the worm's nose first touches the food patch. It is
stored in ``<ds>/qc/encounter.json`` (``confocal_volume`` = acquisition volume number) and sets the
pre-encounter baseline of dR/R0, so it has to be confirmed by eye for every sensor recording.

    from g5ht_processing.labels.encounter import EncounterLabeller
    EncounterLabeller(datasets).show()

For the chosen recording the widget plots speed, pumping and the global signal against time with
every existing label (saved label, automatic suggestion, metadata.json value) and a movable
candidate line, and shows NIR camera frames just before, at and just after the candidate. "save"
writes the label with ``preproc.annotate.set_encounter`` (the previous one is kept as ``.bak``).
After saving, re-run stage B so the baseline uses it: ``g5ht preprocess --nd2 <ds> --stages signal``.
"""
from __future__ import annotations

import os

import numpy as np

from ..common.datasets import Dataset
from ..preproc import annotations as ann
from ..preproc import io

BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#898781', '#e1e0d9'


def needs_label(dss, include_unconfirmed: bool = True) -> list:
    """Datasets without ``qc/encounter.json`` (GFP controls excluded: they have no encounter baseline)."""
    from ..preproc.params import infer_dataset_kind
    out = []
    for d in dss:
        d = d if isinstance(d, Dataset) else Dataset.from_path(d)
        if infer_dataset_kind(d.dir) == 'gfp_control':
            continue
        if not os.path.exists(ann.encounter_json_path(d.dir)) and (include_unconfirmed or not ann.read_metadata(d.dir).get('encounter_frame')):
            out.append(d)
    return out


def load_traces(ds) -> dict:
    """Small per-volume traces of one recording (from preprocessed.zarr; only 1-D / 2-D arrays are read)."""
    pp = io.load_preprocessed(ds)
    t = np.asarray(pp.t_s, float)
    out = {'t': t, 'frame_ok': np.asarray(pp.frame_ok, bool), 'pp': pp}
    for k in ('beh_speed', 'beh_velocity', 'beh_pumping', 'global_signal'):
        out[k] = np.asarray(getattr(pp, k), float)[:len(t)] if pp.has(k) else None
    k = 'pooled_kymo_ap_t' if pp.has('pooled_kymo_ap_t') else 'kymo_ap_t'
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out['signal'] = np.nanmean(np.where(out['frame_ok'][:, None], np.asarray(getattr(pp, k), float), np.nan), axis=1)
    return out


def existing_labels(ds) -> dict:
    """{'saved': volume or None, 'metadata': ..., 'suggestion': ..., 'suggestion_confident': bool}."""
    saved = (io.read_json(ann.encounter_json_path(ds.dir)) or {}).get('confocal_volume')
    sug = io.read_json(ann.suggestion_path(ds.dir)) or {}
    return {'saved': saved, 'metadata': ann.read_metadata(ds.dir).get('encounter_frame'),
            'suggestion': sug.get('frame'), 'suggestion_confident': bool(sug.get('confident'))}


def nir_frames(ds, volumes) -> list:
    """NIR camera frames at the middle of the given confocal volumes: list of (volume, 2-D array or None)."""
    import h5py
    from ..nir.sync import load_sync_h5
    sp = ds.path('nir', 'sync_results.h5')
    if not (os.path.exists(sp) and os.path.exists(ds.nir_h5)):
        return [(v, None) for v in volumes]
    c2n = load_sync_h5(sp)['confocal_to_nir']
    out = []
    with h5py.File(ds.nir_h5, 'r') as f:
        d = f['img_nir']
        for v in volumes:
            ii = np.asarray(c2n[int(v)], int) if 0 <= int(v) < len(c2n) else np.array([], int)
            out.append((v, np.asarray(d[int(ii[ii.size // 2])]) if ii.size and ii[ii.size // 2] < d.shape[0] else None))
    return out


def figure(ds, tr, labels, candidate, span_s=4.0):
    """Traces with every label and the candidate, over NIR frames around the candidate."""
    import matplotlib.pyplot as plt
    t, ok = tr['t'], tr['frame_ok']
    rows = [('beh_speed', 'speed (mm/s)', AQUA), ('beh_pumping', 'pumping (Hz)', ORANGE), ('signal', 'dR/R0\n(mean over A-P)', BLUE)]
    rows = [r for r in rows if tr.get(r[0]) is not None]
    fig = plt.figure(figsize=(13, 2.0 * len(rows) + 3.6))
    gs = fig.add_gridspec(len(rows) + 1, 3, height_ratios=[1] * len(rows) + [1.9])
    axes = [fig.add_subplot(gs[i, :]) for i in range(len(rows))]
    marks = [('saved', labels['saved'], INK, '-'), ('suggestion', labels['suggestion'], MUTED, '--'),
             ('metadata.json', labels['metadata'], MUTED, ':')]
    for ax, (k, lab, c) in zip(axes, rows):
        ax.plot(t, np.where(ok, tr[k], np.nan) if k == 'signal' else tr[k], lw=0.9, color=c)
        ax.set_ylabel(lab, fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.tick_params(labelsize=8, colors=MUTED)
        for name, v, col, ls in marks:
            if v is not None and 0 <= int(v) < len(t):
                ax.axvline(t[int(v)], color=col, lw=1.1, ls=ls, label=f'{name}: vol {int(v)}' if ax is axes[0] else None)
        ax.axvline(t[candidate], color='#d03b3b', lw=1.4, label=f'candidate: vol {candidate} ({t[candidate]:.1f} s)' if ax is axes[0] else None)
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
    axes[0].legend(fontsize=8, frameon=False, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0))
    axes[-1].set_xlabel('time (s)')
    dv = max(1, int(round(span_s / max(np.nanmedian(np.diff(t)), 1e-6))))
    vols = [int(np.clip(candidate + k, 0, len(t) - 1)) for k in (-dv, 0, dv)]
    for j, (v, img) in enumerate(nir_frames(ds, vols)):
        ax = fig.add_subplot(gs[-1, j])
        ax.set_axis_off()
        if img is None:
            ax.text(0.5, 0.5, 'NIR frame not available', ha='center', va='center', transform=ax.transAxes, color=MUTED)
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(f"NIR camera, vol {v} ({t[v] - t[candidate]:+.1f} s)" + ('  = candidate' if v == candidate else ''), fontsize=9)
    fig.tight_layout()
    return fig


class EncounterLabeller:
    """Dropdown of recordings, a volume slider for the candidate encounter, and a save button."""

    def __init__(self, dss, span_s: float = 4.0):
        import ipywidgets as W
        self.dss = [d if isinstance(d, Dataset) else Dataset.from_path(d) for d in dss]
        self.span_s = span_s
        self.tr = self.labels = None
        self.dd = W.Dropdown(options=[(self._name(i), i) for i in range(len(self.dss))], value=0 if self.dss else None,
                             layout=W.Layout(width='720px'))
        self.prev, self.next = W.Button(description='previous'), W.Button(description='next')
        self.vol = W.IntSlider(description='volume', min=0, max=1, value=0, continuous_update=False, layout=W.Layout(width='720px'))
        self.step = {k: W.Button(description=k, layout=W.Layout(width='52px')) for k in ('-10', '-1', '+1', '+10')}
        self.use_sug = W.Button(description='go to suggestion')
        self.note = W.Text(description='note', layout=W.Layout(width='420px'))
        self.save = W.Button(description='save encounter', button_style='primary')
        self.msg, self.out = W.HTML(), W.Output()
        self.prev.on_click(lambda _: self._move(-1))
        self.next.on_click(lambda _: self._move(+1))
        for k, b in self.step.items():
            b.on_click(lambda _, k=int(k): setattr(self.vol, 'value', int(np.clip(self.vol.value + k, self.vol.min, self.vol.max))))
        self.use_sug.on_click(lambda _: self._goto(self.labels.get('suggestion') if self.labels else None))
        self.save.on_click(self._save)
        self.dd.observe(lambda c: self._load(), names='value')
        self.vol.observe(lambda c: self._draw(), names='value')
        self.box = W.VBox([W.HBox([self.prev, self.next, self.dd]), W.HBox([self.vol] + list(self.step.values())),
                           W.HBox([self.use_sug, self.note, self.save]), self.msg, self.out])

    def _name(self, i):
        d = self.dss[i]
        lab = existing_labels(d)
        st = 'labelled' if lab['saved'] is not None else 'metadata only' if lab['metadata'] is not None else 'no label'
        return f"{i + 1:02d}  [{st}]  {d.name.replace('date-', '')}"

    def _move(self, k):
        if self.dss:
            self.dd.value = (self.dd.value + k) % len(self.dss)

    def _goto(self, v):
        if v is not None:
            self.vol.value = int(np.clip(int(v), self.vol.min, self.vol.max))

    def _load(self):
        self.out.clear_output()
        self.msg.value = ''
        if self.dd.value is None:
            return
        ds = self.dss[self.dd.value]
        try:
            self.tr = load_traces(ds)
        except FileNotFoundError as e:
            self.tr = None
            self.msg.value = f'<b>{ds.name}</b>: {e}'
            return
        self.labels = existing_labels(ds)
        start = next((self.labels[k] for k in ('saved', 'suggestion', 'metadata') if self.labels[k] is not None), len(self.tr['t']) // 2)
        self.vol.unobserve_all('value')
        self.vol.max = len(self.tr['t']) - 1
        self.vol.value = int(np.clip(int(start), 0, self.vol.max))
        self.vol.observe(lambda c: self._draw(), names='value')
        self._draw()

    def _draw(self):
        if self.tr is None:
            return
        import matplotlib.pyplot as plt
        from IPython.display import display
        self.out.clear_output(wait=True)
        with self.out:
            fig = figure(self.dss[self.dd.value], self.tr, self.labels, int(self.vol.value), self.span_s)
            display(fig)
            plt.close(fig)

    def _save(self, _):
        from ..preproc.annotate import set_encounter
        ds = self.dss[self.dd.value]
        v = int(self.vol.value)
        with self.out:
            set_encounter(ds, v, note=self.note.value)
        self.labels = existing_labels(ds)
        i = self.dd.value
        self.dd.unobserve_all('value')
        self.dd.options = [(self._name(k), k) for k in range(len(self.dss))]
        self.dd.value = i
        self.dd.observe(lambda c: self._load(), names='value')
        self.msg.value = (f'saved <b>volume {v}</b> ({self.tr["t"][v]:.1f} s) for {ds.name}. '
                          f'Re-run stage B: <code>g5ht preprocess --nd2 {ds.nd2} --stages signal</code>')
        self._draw()

    def show(self):
        from IPython.display import display
        display(self.box)
        self._load()
        return self
