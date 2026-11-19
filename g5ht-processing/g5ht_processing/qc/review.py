"""Browse the saved plots and movies of every recording in a datasets.txt section (notebook helpers).

Used by ``notebooks/recording_review.ipynb``. Nothing here computes: it only finds and displays files
the pipeline already wrote, and says which command writes the ones that are missing.

    from g5ht_processing.qc import review as RV
    dss = RV.datasets_in('PREPROCESS')
    RV.status_table(dss)                 # one scorecard row per recording
    RV.Browser(dss).show()               # dropdown + tabs: plots and movies of one recording
    RV.contact_sheet(dss, 'valid_extent')
    RV.missing(dss)                      # what is not there yet, grouped by the command that makes it
"""
from __future__ import annotations

import glob
import os

from ..common.datasets import Dataset, parse_datasets
from ..common.paths import DATASETS_TXT
from . import recording

# tab -> list of (title, path relative to the dataset dir (glob allowed), command that writes it)
CATALOG = {
    'Scorecard': [
        ('scorecard', 'review/scorecard.json', 'g5ht review'),
        ('preprocessing QC checks', 'preprocess/qc/qc_report.txt', 'g5ht preprocess'),
    ],
    'Behaviour': [
        ('behaviour per confocal volume', 'review/behavior.png', 'g5ht review'),
        ('NIR behaviour summary (20 frames/s)', 'nir/behaviors.png', 'g5ht nir run'),
        ('worm tracking', 'nir/worm_tracking.png', 'g5ht nir run'),
    ],
    'Confocal movies': [
        ('all three projections', 'review/mip_all.mp4', 'g5ht review-movies'),
        ('z projection (x-y view)', 'review/mip_z.mp4', 'g5ht review-movies'),
        ('y projection (x-z side view)', 'review/mip_y.mp4', 'g5ht review-movies'),
        ('x projection (y-z end view)', 'review/mip_x.mp4', 'g5ht review-movies'),
        ('x projection, nerve-ring ROI voxels only (needs roi.tif)', 'review/mip_x_nerve_ring.mp4', 'g5ht review-movies'),
    ],
    'Signal + kymograph': [
        ('signal and A-P kymographs', 'review/signal.png', 'g5ht review'),
        ('population signal', 'preprocess/qc/population.png', 'g5ht preprocess'),
        ('kymograph with posture', 'preprocess/qc/kymograph.png', 'g5ht preprocess'),
        ('example voxels', 'preprocess/qc/traces.png', 'g5ht preprocess'),
    ],
    'Valid extent': [
        ('valid region on the RFP z-projection', 'review/valid_extent.png', 'g5ht review'),
        ('where data was lost', 'review/exclusions.png', 'g5ht review'),
        ('voxel mask per z-plane', 'preprocess/qc/mask.png', 'g5ht preprocess'),
    ],
    'Registration': [
        ('registration quality per frame and z', 'preprocess/qc/frames.png', 'g5ht preprocess'),
        ('validation figures (finetuned)', 'validation/finetuned/*.png', 'g5ht validate'),
        ('validation figures (elastix)', 'validation/registration/*.png', 'g5ht validate'),
        ('fixed (magenta) vs registered (green)', 'validation/finetuned/registered_finetuned_overlay.mp4', 'g5ht validate'),
    ],
    'NIR': [
        ('NIR camera next to the confocal MIP', 'review/nir_confocal_synced.mp4', 'g5ht review-movies'),
        ('head/tail orientation check', 'nir/orient_check.png', 'g5ht nir run'),
        ('oriented splines', 'nir/oriented_splines.png', 'g5ht nir run'),
        ('NIR video with spline (large: open the file)', 'nir/nir_video_spline.mp4', 'g5ht nir run'),
    ],
    'Labels': [
        ('encounter changepoints', 'preprocess/qc/encounter.png', 'g5ht preprocess'),
        ('ROIs on the fixed frame', 'roi_overlay.png', 'g5ht roi check'),
    ],
}
MAX_EMBED_MB = 200                      # larger movies are listed by path instead of embedded


def datasets_in(section='PREPROCESS', datasets_txt=None, only=None) -> list:
    """Datasets of a datasets.txt section, in file order. ``only``: keep names containing this text."""
    dss = [Dataset(p) for p in parse_datasets(str(datasets_txt or DATASETS_TXT), section)]
    if only:
        dss = [d for d in dss if only in d.name]
    return dss


def files(ds, rel) -> list:
    return sorted(glob.glob(os.path.join(ds.dir, rel)))


def status_table(dss, columns=None):
    """Scorecard of every recording as a colour-coded table (returns a pandas Styler)."""
    df = recording.scorecard_table(dss)
    cols = columns or ['dataset', 'verdict', 'bad_frame_frac', 'pooled_ap_valid_frac', 'pooled_footprint_valid_frac',
                       'footprint_valid_frac', 'pooled_kymo_noise', 'encounter_source', 'encounter_time_s', 'labels_todo',
                       'review_figures', 'review_movies', 'reasons']
    cols = [c for c in cols if c in df.columns]
    short = df[cols].copy()
    short['dataset'] = short['dataset'].str.replace('date-', '', regex=False)

    def colour(v):
        c = recording.STATUS_COLOR.get(v)
        return f'background-color: {c}33; font-weight: 600' if c else ('color: #898781' if v == 'MISSING' else '')

    fmt = {c: '{:.0%}' for c in cols if c.endswith('_frac')}
    fmt.update({'pooled_kymo_noise': '{:.3f}', 'encounter_time_s': '{:.0f}'})
    sty = short.style.map(colour, subset=['verdict']).format(fmt, na_rep='-')
    return sty.set_properties(subset=['reasons'], **{'white-space': 'normal', 'min-width': '28em', 'text-align': 'left'})


def missing(dss, tabs=None):
    """Outputs that do not exist yet -> DataFrame (command, file, number of datasets, example dataset)."""
    import pandas as pd
    rows = []
    for tab, items in CATALOG.items():
        if tabs and tab not in tabs:
            continue
        for title, rel, cmd in items:
            lack = [d.name for d in dss if not files(d, rel)]
            if lack:
                rows.append({'command': cmd, 'file': rel, 'missing_in': len(lack), 'of': len(dss), 'example': lack[0]})
    return pd.DataFrame(rows).sort_values(['command', 'file']).reset_index(drop=True) if rows else pd.DataFrame(
        columns=['command', 'file', 'missing_in', 'of', 'example'])


def _show_file(path, width=1000):
    from IPython.display import Image, Video, display
    ext = os.path.splitext(path)[1].lower()
    if ext == '.png':
        display(Image(filename=path, width=width))
    elif ext == '.mp4':
        mb = os.path.getsize(path) / 1e6
        if mb > MAX_EMBED_MB:
            print(f'  {mb:.0f} MB, too large to embed. Open: {path}')
        else:
            display(Video(path, embed=True, width=width, html_attributes='controls loop muted'))
    elif ext == '.json':
        from ..preproc.io import read_json
        d = read_json(path, {})
        if 'verdict' in d:
            print(f"verdict: {d['verdict']}")
            for r in d.get('reasons') or ['no problems found']:
                print(f'  - {r}')
            print()
            skip = {'verdict', 'reasons', 'dataset', 'out_dir', 'n_fail'}
            for k, v in d.items():
                if k not in skip:
                    print(f"  {k:30s} {v:.3f}" if isinstance(v, float) else f'  {k:30s} {v}')
        else:
            print(d)
    else:
        with open(path) as f:
            print(f.read())


def show_tab(ds, tab, width=1000):
    """Display every existing file of one tab for one dataset; say how to make the missing ones."""
    for title, rel, cmd in CATALOG[tab]:
        hits = files(ds, rel)
        if not hits:
            print(f'[missing] {title}: {rel}\n          make it with: {cmd} --nd2 {ds.nd2}\n')
            continue
        for p in hits:
            print(f'{title}' + (f'  ({os.path.basename(p)})' if len(hits) > 1 else '') + f'\n  {p}')
            _show_file(p, width)
    if tab == 'Labels':
        from ..labels.handoff import label_status
        st = label_status(ds)
        print('labels: ' + ', '.join(f'{k} = {v}' for k, v in st.items() if k != 'dataset'))


class Browser:
    """Step through the recordings of a section: dropdown / previous / next, one tab of outputs at a time."""

    def __init__(self, dss, width=1000, tab='Scorecard'):
        import ipywidgets as W
        self.dss, self.width = list(dss), width
        sc = {}
        for d in self.dss:
            p = os.path.join(d.dir, 'review', 'scorecard.json')
            if os.path.exists(p):
                from ..preproc.io import read_json
                sc[d.name] = (read_json(p, {}) or {}).get('verdict', '?')
        opts = [(f"{i + 1:02d}  [{sc.get(d.name, 'no review')}]  {d.name.replace('date-', '')}", i) for i, d in enumerate(self.dss)]
        self.dd = W.Dropdown(options=opts, value=0 if opts else None, layout=W.Layout(width='720px'))
        self.prev, self.next = W.Button(description='previous'), W.Button(description='next')
        self.tabs = W.ToggleButtons(options=list(CATALOG), value=tab, style={'button_width': 'auto'})
        self.out = W.Output()
        self.prev.on_click(lambda _: self._step(-1))
        self.next.on_click(lambda _: self._step(+1))
        self.dd.observe(lambda c: self._draw(), names='value')
        self.tabs.observe(lambda c: self._draw(), names='value')
        self.box = W.VBox([W.HBox([self.prev, self.next, self.dd]), self.tabs, self.out])

    def _step(self, k):
        if self.dss:
            self.dd.value = (self.dd.value + k) % len(self.dss)

    def _draw(self):
        self.out.clear_output(wait=True)
        if self.dd.value is None:
            return
        with self.out:
            show_tab(self.dss[self.dd.value], self.tabs.value, self.width)

    def show(self):
        from IPython.display import display
        display(self.box)
        self._draw()
        return self


def contact_sheet(dss, figure='valid_extent', ncols=2, width=9.0, only_verdict=None):
    """One saved review figure (``behavior`` / ``signal`` / ``valid_extent`` / ``exclusions``) for every recording."""
    import matplotlib.pyplot as plt
    from ..preproc.io import read_json
    items = []
    for d in dss:
        p = os.path.join(d.dir, 'review', f'{figure}.png')
        v = (read_json(os.path.join(d.dir, 'review', 'scorecard.json'), {}) or {}).get('verdict', '')
        if os.path.exists(p) and (only_verdict is None or v in only_verdict):
            items.append((d, p, v))
    if not items:
        print(f'no review/{figure}.png found: run `g5ht slurm review`')
        return None
    imgs = [plt.imread(p) for _, p, _ in items]
    nrows = -(-len(items) // ncols)
    asp = max(im.shape[0] / im.shape[1] for im in imgs)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, width * asp * nrows + 0.3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (d, _, v), im in zip(axes.ravel(), items, imgs):
        ax.imshow(im)
        ax.set_title(f"{d.name.replace('date-', '')}   [{v}]", fontsize=9, loc='left')
    fig.tight_layout()
    return fig
