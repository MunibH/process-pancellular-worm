"""Flip through every dataset of a ``g5ht-processing/datasets.txt`` section: the global 1-D signal with its peaks,
troughs, rises and falls, and the velocity — and, for every dataset that cannot be shown (fully), what is missing
and the processing steps that produce it.

    from g5ht_analysis.global1d import browse as B
    B.sections()                              # every section header with its number of datasets
    st = B.status_table('DONE')               # one row per dataset: what is there, what is missing, the fix
    B.Browser('DONE', cfg).show()             # dropdown + ◀ ▶ (ipywidgets); or B.show(B.section_paths('DONE')[0], cfg)

Data come straight from ``<dataset>/preprocess/preprocessed.zarr`` (no worms.csv entry and no analysis cache needed):
global signal = mean of ``zmip`` over (h, w) (= ``Recording.traces()['global_zmip']``), velocity = ``beh_velocity``
(NIR, imported by the preprocess signal stage), encounter = the zarr's ``encounter`` attrs. Reading a dataset takes a
few seconds (the z-max projection); traces are kept in memory for the session.

Section parsing differs from ``g5ht_processing.common.datasets.read_section`` on purpose: there a section ends at
*any* line starting with ``#``, so a comment directly under a header (as under ``# DONE``) empties it. Here a
section runs to the next *header* — a ``# NAME`` line whose name is upper-case (``STAGE1``, ``PREPROCESS``, ``DONE``,
...); other ``#`` lines are comments. Free-text headings (``# GFP control worms``) can be selected by their full text.
"""
from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

HEADER = re.compile(r'^#\s+([A-Z][A-Z0-9_]+)\s*$')
FIX_DOC = 'g5ht-processing/GUIDE.md'


def datasets_file() -> str:
    from g5ht_processing.common.paths import DATASETS_TXT
    return str(DATASETS_TXT)


# ----------------------------------------------------------------------------- datasets.txt
def _parse(path: str):
    """[(header text, is_upper_header, [(nd2, note), ...])] in file order."""
    out, cur = [], None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if line.startswith('#'):
                txt = line.lstrip('#').strip()
                if HEADER.match(line):                       # a processing section: # STAGE1, # PREPROCESS, # DONE
                    cur = (txt, True, [])
                    out.append(cur)
                elif txt and (cur is None or not cur[1]):    # free-text heading outside a processing section
                    cur = (txt, False, [])
                    out.append(cur)
                continue                                     # (inside a processing section: just a comment)
            if line and cur is not None:
                m = re.match(r'^(\S+?\.nd2)\s*(?:\((.*)\))?\s*$', line)
                if m:
                    cur[2].append((m.group(1), (m.group(2) or '').strip()))
    return out


def sections(path: str | None = None) -> pd.DataFrame:
    """Every section of datasets.txt with its number of datasets (upper-case headers are the processing sections)."""
    rows = [{'section': h, 'processing section': up, 'datasets': len(items)} for h, up, items in _parse(path or datasets_file())]
    return pd.DataFrame(rows)


def section_items(section: str, path: str | None = None) -> list:
    """[(nd2, note)] under ``section`` (an upper-case header name, or the start of a free-text heading)."""
    groups = _parse(path or datasets_file())
    hit = [g for g in groups if g[0] == section] or [g for g in groups if g[0].startswith(section)]
    if not hit:
        raise KeyError(f'no section {section!r} in {path or datasets_file()}; '
                       f'sections: {[g[0] for g in groups if g[1]]}')
    return hit[0][2]


def section_paths(section: str, path: str | None = None) -> list:
    return [p for p, _ in section_items(section, path)]


# ----------------------------------------------------------------------------- diagnosis
@dataclass
class Check:
    item: str
    status: str          # 'ok' | 'missing' | 'warn'
    detail: str
    fix: str = ''


def _upstream(d) -> Check:
    """Why there is no preprocessed.zarr: the furthest processing step that has output, and the next command."""
    if d.exists('preprocess', 'extract.zarr'):
        return Check('preprocessed.zarr', 'missing', 'extract.zarr exists but the signal stage never finished',
                     'g5ht slurm preprocess --time 1:00:00 --mem 24G -- --stages signal   (dataset in # PREPROCESS; GUIDE §11)')
    if d.exists('registered_finetuned.zarr'):
        return Check('preprocessed.zarr', 'missing', 'registered_finetuned.zarr exists, preprocessing not run',
                     'put the dataset under # PREPROCESS, then g5ht slurm preprocess   (GUIDE §11)')
    if d.exists('registered_elastix.zarr'):
        return Check('preprocessed.zarr', 'missing', 'only registered_elastix.zarr exists (no WHOLISTIC)',
                     'g5ht slurm preprocess -- --reg-type registered_elastix, or run WHOLISTIC + zarr first (GUIDE §6, §7, §11)')
    if d.exists('registered_finetuned'):
        return Check('preprocessed.zarr', 'missing', 'WHOLISTIC output exists but no zarr',
                     '# MAKE_ZARR: g5ht slurm zarr, then # PREPROCESS: g5ht slurm preprocess   (GUIDE §7, §11)')
    if d.exists('registered_elastix'):
        return Check('preprocessed.zarr', 'missing', 'elastix registration exists, no WHOLISTIC / zarr',
                     '# WHOLISTIC: g5ht slurm wholistic → # MAKE_ZARR: g5ht slurm zarr → g5ht slurm preprocess   (GUIDE §6–7, §11)')
    if d.fixed_tif or d.exists('warped'):
        return Check('preprocessed.zarr', 'missing', 'stage 2 steps 8–10 done, registration (step 11) not',
                     '# STAGE2: g5ht slurm register, then WHOLISTIC → zarr → preprocess   (GUIDE §4, §6, §7, §11)')
    if d.exists('spline.json') or d.exists('label.tif'):
        return Check('preprocessed.zarr', 'missing', 'stage 1 done, stage 2 not',
                     'nose annotation (GUIDE §3) → # STAGE2: g5ht slurm stage2 → register → wholistic → zarr → preprocess')
    if os.path.isdir(d.dir):
        return Check('preprocessed.zarr', 'missing', 'no confocal processing output found',
                     '# STAGE1: g5ht slurm stage1, then the whole chain (GUIDE §2–11)')
    if not os.path.exists(d.nd2):
        root = '/'.join(d.nd2.split('/')[:3])
        return Check('preprocessed.zarr', 'missing', f'neither the .nd2 nor its output directory exists here '
                     f'({root} is not reachable from this machine, or the path is wrong)',
                     'copy / move the recording under /orcd/data/flavell/001/g5ht/DATA/<date>/ and fix datasets.txt, '
                     'then # STAGE1: g5ht slurm stage1 and the rest of the chain (GUIDE §2–11)')
    return Check('preprocessed.zarr', 'missing', f'no output directory {d.dir}',
                 '# STAGE1: g5ht slurm stage1 (the dataset has never been processed; GUIDE §2)')


def diagnose(nd2: str) -> list:
    """Everything the browser needs, as ``Check`` rows (cheap: file tests, zarr attrs, the 1-D behaviour arrays)."""
    import zarr
    from g5ht_processing.common.datasets import Dataset
    d = Dataset(nd2)
    out = []
    if not os.path.exists(nd2):
        out.append(Check('nd2', 'warn', 'the .nd2 file is not at this path (outputs may still exist)',
                         'fix the path in datasets.txt if the recording moved'))
    zp = d.path('preprocess', 'preprocessed.zarr')
    if not os.path.exists(zp):
        out.append(_upstream(d))
        out += _nir_checks(d, None, zarr_exists=False)
        return out
    try:
        g = zarr.open_group(zp, mode='r')
    except Exception as e:  # noqa: BLE001
        return out + [Check('preprocessed.zarr', 'missing', f'cannot be opened ({e.__class__.__name__}: {e})',
                            're-run g5ht slurm preprocess (a crashed run leaves a partial zarr)')]
    a = dict(g.attrs)
    if int(a.get('schema_version', 1)) < 2:
        return out + [Check('preprocessed.zarr', 'missing', 'legacy schema v1',
                            'g5ht slurm preprocess (re-runs extract + signal; GUIDE §11)')]
    keys = set(g.array_keys())
    out.append(Check('preprocessed.zarr', 'ok', f"schema {a.get('schema_version')}.{a.get('schema_minor', 0)}"))
    out.append(Check('global signal (zmip)', 'ok', 'zmip present') if 'zmip' in keys else
               Check('global signal (zmip)', 'missing', 'preprocessed.zarr has no zmip',
                     'g5ht slurm preprocess --time 1:00:00 --mem 24G -- --stages signal'))
    enc = (a.get('encounter') or {}).get('frame')
    src = (a.get('encounter') or {}).get('source', '')
    out.append(Check('encounter', 'ok', f'volume {enc} ({src})') if enc is not None else
               Check('encounter', 'warn', 'no encounter label: shown on the recording clock, whole recording',
                     'g5ht encounter suggest/set/accept --nd2 … (GUIDE §10), then preprocess -- --stages signal'))
    out += _nir_checks(d, g if 'beh_velocity' in keys else None, zarr_exists=True)
    return out


def _nir_checks(d, g, zarr_exists: bool) -> list:
    """Velocity: raw NIR video -> nir_rez.h5 (format 2) -> beh_velocity in preprocessed.zarr (``g`` None = absent)."""
    rez = d.path('nir', 'nir_rez.h5')
    out = []
    if not os.path.exists(rez):
        out.append(Check('velocity', 'missing', 'no nir/nir_rez.h5 (NIR behaviour pipeline not run)',
                         '# NIR: g5ht slurm nir (needs the raw <name>.h5 NIR video next to the .nd2; GUIDE §8), '
                         'then g5ht slurm preprocess -- --stages signal'))
        if not os.path.exists(d.nir_h5):
            out[-1].detail += f'; raw NIR video {os.path.basename(d.nir_h5)} not found either'
        return out
    try:
        from g5ht_processing.nir.rez import format_version
        v = format_version(rez)
    except Exception:  # noqa: BLE001
        v = None
    if v is not None and v < 2:
        out.append(Check('velocity version', 'missing', f'nir_rez.h5 format_version {v}: velocity has the sign bug',
                         'g5ht slurm nir-locomotion, then g5ht slurm preprocess -- --stages signal (GUIDE App. A)'))
    if g is None:
        if zarr_exists:
            out.append(Check('velocity', 'missing', 'nir_rez.h5 exists but preprocessed.zarr has no beh_velocity',
                             'g5ht slurm preprocess -- --stages signal (imports behaviour onto the volume clock)'))
        else:
            out.append(Check('velocity', 'warn', 'nir_rez.h5 exists; preprocessing will import it', ''))
        return out
    v_ = np.asarray(g['beh_velocity'][...], float)
    frac = float(np.isfinite(v_).mean()) if v_.size else 0.0
    if frac < 0.05:
        out.append(Check('velocity', 'missing', f'beh_velocity is NaN on {1 - frac:.0%} of volumes (NIR sync / '
                         'tracking failed)', 'check nir/ figures and sync_results.h5; re-run g5ht slurm nir (GUIDE §8)'))
    elif frac < 0.7:
        out.append(Check('velocity', 'warn', f'beh_velocity finite on only {frac:.0%} of volumes',
                         'check nir/ tracking (GUIDE §8)'))
    else:
        out.append(Check('velocity', 'ok', f'finite on {frac:.0%} of volumes' + (f', nir_rez v{v}' if v else '')))
    return out


def can_plot(checks) -> bool:
    return not any(c.status == 'missing' and c.item in ('preprocessed.zarr', 'global signal (zmip)') for c in checks)


def status_table(section: str, path: str | None = None) -> pd.DataFrame:
    """One row per dataset of ``section``: signal / encounter / velocity status, the datasets.txt note, whether it
    can be plotted, and the first fix needed."""
    rows = []
    for nd2, note in section_items(section, path):
        try:
            ch = diagnose(nd2)
        except Exception as e:  # noqa: BLE001
            ch = [Check('diagnosis', 'missing', f'{e.__class__.__name__}: {e}', '')]
        st = {c.item: c.status for c in ch}
        bad = [c for c in ch if c.status != 'ok']
        vel = st.get('velocity', '—')
        if st.get('velocity version') == 'missing':
            vel = 'v1 (sign bug)'
        rows.append({'dataset': os.path.basename(nd2)[:-4], 'signal': st.get('global signal (zmip)', st.get('preprocessed.zarr', '?')),
                     'encounter': st.get('encounter', '—'), 'velocity': vel,
                     'plottable': can_plot(ch), 'note (datasets.txt)': note,
                     'first issue': f'{bad[0].item}: {bad[0].detail}' if bad else '',
                     'fix': bad[0].fix if bad else ''})
    return pd.DataFrame(rows)


def report(checks) -> str:
    sym = {'ok': '✓', 'warn': '!', 'missing': '✗'}
    lines = []
    for c in checks:
        lines.append(f"  {sym[c.status]} {c.item:22s} {c.detail}")
        if c.fix and c.status != 'ok':
            lines.append(f"      → {c.fix}")
    return '\n'.join(lines)


# ----------------------------------------------------------------------------- loading
_RAW = {}


def raw_from_nd2(nd2: str) -> dict:
    """The raw per-volume dict ``data.from_raw`` takes, read from preprocessed.zarr (cached in memory)."""
    if nd2 in _RAW:
        return _RAW[nd2]
    import zarr
    from g5ht_processing.common.datasets import Dataset
    d = Dataset(nd2)
    g = zarr.open_group(d.path('preprocess', 'preprocessed.zarr'), mode='r')
    keys = set(g.array_keys())
    get = lambda k: np.asarray(g[k][...], float) if k in keys else None      # noqa: E731
    t = get('t_s')
    zm = g['zmip']
    T = zm.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sig = np.concatenate([np.nanmean(np.asarray(zm[i:i + 200], float), axis=(1, 2)) for i in range(0, T, 200)])
    if t is None:
        t = np.arange(T) / float(g.attrs.get('fps', 1 / 0.533))
    t = t[:T]
    nan = np.full(T, np.nan)
    fit = lambda x: nan.copy() if x is None else np.r_[x[:T], np.full(max(0, T - len(x)), np.nan)]   # noqa: E731
    enc = (dict(g.attrs).get('encounter') or {}).get('frame')
    v = fit(get('beh_velocity'))
    strain = d.strain.lower()
    r = dict(name=d.name, group='gfp' if 'gfp' in strain else 'g5ht', t_abs=t, t_enc=float(t[int(enc)]) if enc is not None else None,
             sig=sig, velocity=v, speed=fit(get('beh_speed')) if 'beh_speed' in keys else np.abs(v),
             head_curv=fit(get('beh_posture_head_curv')), pumping=fit(get('beh_pumping')),
             reversal=fit(get('beh_reversal')) if 'beh_reversal' in keys else None,
             frame_ok=np.asarray(g['frame_ok'][...], bool)[:T] if 'frame_ok' in keys else np.ones(T, bool),
             null_region=nan.copy(), kymo=None, window='post', strain=d.strain)
    _RAW[nd2] = r
    return r


def load(nd2: str, cfg: Config):
    """``data.Data`` of any dataset with a preprocessed.zarr (window from ``cfg.load.window``)."""
    from .data import from_raw
    r = dict(raw_from_nd2(nd2))
    r['window'] = cfg.load.window if cfg.load.window in ('post', 'pre', 'all') else 'post'
    if cfg.load.signal != 'S':
        print("[browse] only the global signal S is read from preprocessed.zarr here; load.signal -> 'S'")
    return from_raw(r, cfg.with_(load=dict(signal='S', worm=r['name'])))


# ----------------------------------------------------------------------------- figure
def figure(d, det, ev, cfg: Config, checks=None, note: str = '', title: str = None):
    """Global signal (raw, smoothed) with peaks ▼ / troughs ▲ and the rises / falls shaded; velocity (low-passed,
    µm/s) with reversal onsets; states. Missing pieces are written into the empty panel."""
    import matplotlib.pyplot as plt
    from . import excursions as X
    from .figures import STATE_COLORS_BY_NAME, UM, _kc, _states
    st = cfg.style
    t = d.t
    fig, ax = plt.subplots(3, 1, figsize=(st.width, st.row_h * 2.6), sharex=True,
                           gridspec_kw={'height_ratios': [2.4, 1.3, 0.3]})
    a = ax[0]
    k = set(X.kept(ev, cfg.metrics).id)
    for r in ev.itertuples():
        a.axvspan(r.t0, r.t1, color=_kc(cfg, r.kind), alpha=0.18 if r.id in k else 0.07, lw=0)
    a.plot(t, det['y'], c=st.raw_color, lw=0.6, label='raw')
    a.plot(t, det['s'], c=st.smooth_color, lw=1.5, label=f"smoothed ({det['cfg'].smooth_s:g} s)")
    E = det['extrema']
    for typ, mk in (('peak', 'v'), ('trough', '^')):
        e = E[E.type == typ]
        a.scatter(e.t, e.y, marker=mk, c='k', s=26, zorder=5, label=f'{typ}s ({len(e)})')
    a.set_ylabel(f'S = global_zmip\n[{d.units_label}]')
    a.legend(fontsize=7, ncol=4, loc='upper left')
    vel = d.D['velocity'].to_numpy(float)
    a = ax[1]
    if np.isfinite(vel).any():
        a.plot(t, vel * UM, c='0.78', lw=0.5)
        a.plot(t, d.D['vel_lp'] * UM, c='k', lw=1)
        a.axhline(0, c='0.5', lw=0.5)
        for o in d.rev_onsets:
            a.axvline(t[o], c=STATE_COLORS_BY_NAME['reverse'], lw=0.7, alpha=0.7)
        _states(ax[2], d.D)
    else:
        why = next((c for c in (checks or []) if c.item.startswith('velocity') and c.status != 'ok'), None)
        a.text(0.5, 0.5, 'no velocity' + (f': {why.detail}\n→ {why.fix}' if why else ''), ha='center', va='center',
               transform=a.transAxes, fontsize=8, color='0.3', wrap=True)
        ax[2].set_yticks([])
    a.set_ylabel('velocity\n[µm/s]')
    if any(c.item == 'velocity version' and c.status == 'missing' for c in (checks or [])):
        a.set_title('⚠ nir_rez.h5 format 1: this velocity has the sign bug (g5ht slurm nir-locomotion, then preprocess '
                    '-- --stages signal)', fontsize=8, color='#b2182b', loc='left')
    ax[2].set_xlabel('time from encounter (s)' if np.isfinite(d.t_enc) else 'time from recording start (s) — no encounter label')
    n = ev.kind.value_counts()
    warn = [c for c in (checks or []) if c.status != 'ok']
    fig.suptitle((title or f'{d.name}') + f"\n{n.get('rise', 0)} rises, {n.get('fall', 0)} falls · δ = {det['delta']:.3g} "
                 f"({det['cfg'].method}) · window {d.cfg.load.window if np.isfinite(d.t_enc) else 'all (no encounter)'}" + (f' · note: {note}' if note else '')
                 + (f" · ⚠ {', '.join(c.item for c in warn)}" if warn else ''), fontsize=9)
    fig.tight_layout()
    return fig


def show(nd2: str, cfg: Config, note: str = '', title: str = None, verbose: bool = True):
    """Diagnose one dataset, print what is missing and how to get it, and plot it if the signal exists."""
    import matplotlib.pyplot as plt
    from . import excursions as X
    ch = diagnose(nd2)
    if verbose:
        print(f'{os.path.basename(nd2)[:-4]}\n{report(ch)}')
    if not can_plot(ch):
        print('  → nothing to plot until the steps above are done.')
        return None
    d = load(nd2, cfg)
    det, ev = X.run(d)
    fig = figure(d, det, ev, cfg, ch, note, title)
    plt.show()
    return d, det, ev


class Browser:
    """Dropdown + ◀ ▶ over a section's datasets (``only_plottable`` hides those without a signal). Each step prints
    the dataset's diagnosis (✓ / ! / ✗ with the fix) and draws ``figure``. Settings come from ``cfg`` (detector,
    units, window, style); change cfg and call ``.refresh()`` / ``.cfg = ...``."""

    def __init__(self, section: str = 'DONE', cfg: Config | None = None, only_plottable: bool = False,
                 path: str | None = None):
        self.cfg = Config() if cfg is None else cfg
        self.section = section
        self.items = section_items(section, path)
        if only_plottable:
            self.items = [it for it in self.items if can_plot(diagnose(it[0]))]

    def labels(self):
        return [f'{i + 1:02d} {os.path.basename(p)[:-4]}' for i, (p, _) in enumerate(self.items)]

    def draw(self, i: int):
        nd2, note = self.items[i]
        try:
            show(nd2, self.cfg, note=note, title=f'[{i + 1}/{len(self.items)} · {self.section}] {os.path.basename(nd2)[:-4]}')
        except Exception as e:  # noqa: BLE001
            print(f'  ✗ failed while loading / plotting: {e.__class__.__name__}: {e}')

    def show(self):
        import ipywidgets as W
        from IPython.display import display
        if not self.items:
            print(f'section {self.section!r} has no datasets. Sections with datasets:')
            display(sections().query('datasets > 0'))
            return None
        dd = W.Dropdown(options=list(zip(self.labels(), range(len(self.items)))), value=0,
                        layout=W.Layout(width='70%'), description='dataset')
        prev, nxt = W.Button(description='◀', layout=W.Layout(width='50px')), W.Button(description='▶', layout=W.Layout(width='50px'))
        out = W.Output()

        def render(*_):
            out.clear_output(wait=True)
            with out:
                self.draw(dd.value)

        prev.on_click(lambda _: setattr(dd, 'value', (dd.value - 1) % len(self.items)))
        nxt.on_click(lambda _: setattr(dd, 'value', (dd.value + 1) % len(self.items)))
        dd.observe(render, names='value')
        self._dd, self._render = dd, render
        display(W.VBox([W.HBox([prev, dd, nxt]), out]))
        render()
        return self

    def refresh(self):
        if hasattr(self, '_render'):
            self._render()
