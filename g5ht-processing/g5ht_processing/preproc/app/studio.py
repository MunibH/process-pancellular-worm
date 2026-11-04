"""Preprocess Studio: a Dash web app to inspect, annotate, tune and re-run preprocessing.

Tabs
  Datasets     status of every dataset in datasets.txt; click a row to select it
  Frames       registration QC per (frame, z); mark / unmark bad frames; NIR + imaging at a frame
  Encounter    behavior + global signal with data-inferred changepoints; set / accept the encounter
  Mask         live voxel-mask thresholds on the stored QC maps (exclusion reasons on the RFP)
  Signals      z-MIP movie; click a voxel for its channels/ratio/dR/R0 and live method comparison
  Parameters   every PreprocParams field; preview on a few planes, save, run stage B, submit Slurm
  Report       the dataset's QC report.html

Launch on a compute node (it loads a few GB):
    srun -p ou_bcs_normal -c 4 --mem=32G --time=4:00:00 --pty \
        g5ht studio --nd2 /path/worm.nd2 [--port 8060]   |   python -m g5ht_processing.preproc.app [--nd2 ...]
then tunnel from your laptop:  ssh -L 8060:<node>:8060 <user>@<login-host>
"""
from __future__ import annotations

import contextlib
import io as _pyio
import json
import os
import subprocess
import sys
import threading
import traceback
from dataclasses import fields
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
from plotly.subplots import make_subplots

from .. import annotations as ann
from .. import context, io
from ..params import EXCL, EXTRACT_FIELDS, PreprocParams, parse_field, resolve_params, save_dataset_params
from ..voxels import build_valid, primary_reason, reason_counts

ANALYSIS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REASON_COLORS = ['#e6194b', '#3a3a3a', '#6b6b6b', '#e6194b', '#f58231', '#ffe119', '#911eb4',
                 '#4363d8', '#42d4f4', '#f032e6', '#bfef45', '#469990', '#9a6324', '#800000', '#808000']

CSS = """
:root { --bg:#ffffff; --fg:#1d1d1f; --muted:#6b6b70; --card:#f4f4f2; --line:#dedede; --acc:#2563eb; }
@media (prefers-color-scheme: dark) { :root { --bg:#151619; --fg:#e8e8ea; --muted:#9a9aa2;
  --card:#1f2125; --line:#33363c; --acc:#5b8cff; } }
body { margin:0; background:var(--bg); color:var(--fg); font:13px/1.4 system-ui,sans-serif; }
#wrap { padding:10px 14px; }
.bar { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 10px; margin:6px 0; }
.muted { color:var(--muted); } .mono { font-family:ui-monospace,monospace; font-size:12px; white-space:pre-wrap; }
button { background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px;
  padding:4px 10px; cursor:pointer; font-size:12px; } button:hover { border-color:var(--acc); }
button.primary { background:var(--acc); color:#fff; border-color:var(--acc); }
input { background:var(--bg); color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:2px 6px; }
.grid2 { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,1fr); gap:10px; }
.pgrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:4px 14px; }
.pgrid label { font-size:11px; color:var(--muted); display:block; }
.pgrid .stageA label { color:#b35900; }
@media (max-width: 900px) { .grid2 { grid-template-columns:1fr; } }
"""

INDEX = ('<!DOCTYPE html><html><head>{%metas%}<title>Preprocess Studio</title>{%favicon%}{%css%}'
         '<style>' + CSS + '</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}'
         '{%renderer%}</footer></body></html>')

PLOT_CFG = {'displaylogo': False, 'scrollZoom': True}


def _layout(fig, h=None, **kw):
    fig.update_layout(margin=dict(l=50, r=20, t=30, b=35), template='plotly_white',
                      legend=dict(orientation='h', y=1.08, font=dict(size=10)), height=h, **kw)
    return fig


# ======================================================================== state
class LogBuffer(_pyio.TextIOBase):
    def __init__(self):
        self.lines = []
        self._orig = sys.__stdout__

    def write(self, s):
        if s:
            self.lines.append(s)
            self.lines = self.lines[-2000:]
            try:
                self._orig.write(s)
            except Exception:  # noqa: BLE001
                pass
        return len(s)

    def text(self):
        return ''.join(self.lines)[-20000:]


class Studio:
    """Holds the currently loaded dataset; single-user app."""

    def __init__(self, datasets_file: str):
        self.datasets_file = datasets_file
        self.out_dir = None
        self.pp = None
        self.E = None
        self.p = PreprocParams()
        self.beh = None
        self.nir = None
        self.log = LogBuffer()
        self.job = None
        self.preview = None

    # ---- datasets
    def dataset_rows(self):
        rows, section = [], ''
        seen = set()
        if not os.path.exists(self.datasets_file):
            return rows
        for line in open(self.datasets_file):
            s = line.strip()
            if s.startswith('#'):
                section = s.lstrip('# ').strip()
                continue
            if '.nd2' not in s:
                continue
            nd2 = s.split(' (')[0].strip()
            out = os.path.splitext(nd2)[0]
            if out in seen or not os.path.isdir(out):
                continue
            seen.add(out)
            summ = io.read_json(os.path.join(io.preprocess_dir(out), 'qc', 'summary.json'), {}) or {}
            enc = ann.resolve_encounter(out, None, use_auto=False)
            rows.append({
                'dataset': os.path.basename(out), 'section': section[:30],
                'registered': '✓' if os.path.exists(os.path.join(out, f'{self.p.reg_type}.zarr')) else '',
                'extract': '✓' if os.path.exists(io.extract_path(out)) else '',
                'preprocessed': ('v2' if summ else ('v1' if os.path.exists(io.output_path(out)) else '')),
                'encounter': f"{enc['frame']} ({enc['source']})" if enc['frame'] is not None else '',
                '% valid': round(summ.get('pct_valid_of_tissue', np.nan), 1) if summ else None,
                'bad frames': summ.get('n_bad_frames') if summ else None,
                'baseline': (summ.get('baseline') or {}).get('source', '') if summ else '',
                'warnings': sum(1 for q in summ.get('qc', []) if q.startswith('[WARN]')) if summ else None,
                'out_dir': out,
            })
        return rows

    # ---- loading
    def load(self, out_dir: str):
        self.out_dir = out_dir
        self.p = resolve_params(out_dir)
        self.E = io.load_extract(out_dir)
        try:
            self.pp = io.load_preprocessed(out_dir)
            if not hasattr(self.pp, 'meta'):
                self.pp = None          # legacy v1 output: needs re-running
        except FileNotFoundError:
            self.pp = None
        self.beh = context.load_behavior_safe(out_dir, verbose=False)
        self.nir = None
        h5 = out_dir.rstrip('/') + '.h5'
        if os.path.exists(h5):
            try:
                from ...nir.video import NirVideo       # random-access img_nir reader (NIR package)
                self.nir = NirVideo(h5, downsample=2)
            except Exception:  # noqa: BLE001
                self.nir = None
        if self.pp is not None:
            from ..signal import attach_enc_signals
            attach_enc_signals(self.pp, self.beh)
        return self.status()

    def status(self):
        if self.out_dir is None:
            return 'no dataset loaded'
        s = [os.path.basename(self.out_dir)]
        s.append('extract ✓' if self.E is not None else 'extract ✗ (run stage A)')
        s.append(f"output ✓ ({self.pp.meta['created_at']})" if self.pp is not None else 'output ✗ (run stage B)')
        s.append('behavior ✓' if self.beh is not None else 'behavior ✗')
        s.append('NIR movie ✓' if self.nir is not None else 'NIR movie ✗')
        return ' · '.join(s)

    @property
    def T(self):
        if self.pp is not None:
            return len(self.pp.t_s)
        return 0 if self.E is None else self.E.array('gfp').shape[0]

    def t_s(self):
        return np.asarray(self.pp.t_s if self.pp is not None else self.E.t_s)

    # ---- jobs
    def start_job(self, name, fn):
        if self.job is not None and self.job.is_alive():
            return f'a job is already running ({self.job.name})'

        def target():
            with contextlib.redirect_stdout(self.log), contextlib.redirect_stderr(self.log):
                print(f'\n=== {name} started {datetime.now():%H:%M:%S} ===')
                try:
                    fn()
                    print(f'=== {name} finished {datetime.now():%H:%M:%S} ===')
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                    print(f'=== {name} FAILED ===')

        self.job = threading.Thread(target=target, name=name, daemon=True)
        self.job.start()
        return f'started: {name}'


# ======================================================================== figures
def frames_figure(S: Studio):
    pp = S.pp
    T = S.T
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.5, 0.3, 0.2])
    z = pp.zncc_tz
    fig.add_trace(go.Heatmap(z=z.T, colorscale='Viridis', zmin=float(np.nanpercentile(z, 2)), zmax=1,
                             colorbar=dict(len=0.45, y=0.78, title='ZNCC'), hovertemplate='t=%{x} z=%{y} ZNCC=%{z:.3f}'),
                  1, 1)
    zz, tt = np.nonzero(pp.bad_tz.T)
    fig.add_trace(go.Scattergl(x=tt, y=zz, mode='markers', marker=dict(color='red', size=3), name='bad (t,z)'), 1, 1)
    for name, y, c in (('global RFP', pp.global_rfp, '#d62728'), ('global GFP', pp.global_gfp, '#2ca02c')):
        fig.add_trace(go.Scattergl(x=np.arange(T), y=y / np.nanmedian(y), name=name, line=dict(color=c, width=1)), 2, 1)
    bad = np.flatnonzero(~pp.frame_ok)
    man = ann.manual_bad_frames(S.out_dir, T)
    fig.add_trace(go.Scattergl(x=bad, y=np.zeros(len(bad)), mode='markers', name='bad frame (applied)',
                               marker=dict(color='red', symbol='line-ns-open', size=12)), 3, 1)
    fig.add_trace(go.Scattergl(x=man, y=np.ones(len(man)), mode='markers', name='manual (annotations)',
                               marker=dict(color='orange', symbol='line-ns-open', size=12)), 3, 1)
    fig.update_yaxes(title='z', autorange='reversed', row=1, col=1)
    fig.update_yaxes(title='rel. level', row=2, col=1)
    fig.update_yaxes(tickvals=[0, 1], ticktext=['applied', 'manual'], range=[-0.5, 1.5], row=3, col=1)
    fig.update_xaxes(title='volume', row=3, col=1)
    return _layout(fig, 560, dragmode='select')


def encounter_figure(S: Studio):
    pp = S.pp
    sig = {k: v for k, v in (pp.enc_signals or {}).items() if v is not None}
    sug = pp.meta.get('encounter_suggestion') or {}
    fig = make_subplots(rows=max(1, len(sig)), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for i, (name, y) in enumerate(sig.items(), start=1):
        fig.add_trace(go.Scattergl(x=np.arange(len(y)), y=y, name=name, line=dict(width=1)), i, 1)
        est = (sug.get('estimates') or {}).get(name)
        if est:
            fig.add_vline(x=est['frame'], line=dict(color='orange', dash='dash'), row=i, col=1)
        fig.update_yaxes(title=name, row=i, col=1)
    enc = ann.resolve_encounter(S.out_dir, sug)
    if enc['frame'] is not None:
        fig.add_vline(x=enc['frame'], line=dict(color='black', width=2))
    win = (pp.meta.get('baseline') or {}).get('window')
    if win:
        fig.add_vrect(x0=win[0], x1=win[1], fillcolor='green', opacity=0.1, line_width=0)
    fig.update_xaxes(title='volume', row=max(1, len(sig)), col=1)
    return _layout(fig, 140 + 150 * max(1, len(sig)))


def image_fig(img, title, cmap='Gray', zmin=None, zmax=None, h=260):
    fig = go.Figure(go.Heatmap(z=img, colorscale=cmap, zmin=zmin, zmax=zmax, showscale=False,
                               hovertemplate='x=%{x} y=%{y} v=%{z:.3f}<extra></extra>'))
    fig.update_yaxes(autorange='reversed', scaleanchor='x', visible=False)
    fig.update_xaxes(visible=False)
    return _layout(fig, h, title=dict(text=title, font=dict(size=12)))


def frame_images(S: Studio, t: int):
    t = int(np.clip(t, 0, S.T - 1))
    zm = S.pp.zmip[t]
    lo, hi = np.nanpercentile(S.pp.zmip, [2, 98]) if np.isfinite(zm).any() else (0, 1)
    f1 = image_fig(zm, f'z-MIP dR/R0 at volume {t} ({S.t_s()[t]:.1f}s)', 'Magma', lo, hi)
    f2 = go.Figure()
    if S.nir is not None and S.beh is not None:
        try:
            i = S.beh.volume_to_nir_index(t)
            img = S.nir.frame(S.beh.raw_nir_frame(i))
            f2 = image_fig(img, f'NIR frame {i}', 'Gray', *S.nir.clim)
        except Exception as e:  # noqa: BLE001
            f2 = _layout(go.Figure(), 260, title=f'NIR unavailable: {e}')
    else:
        f2 = _layout(go.Figure(), 260, title='no NIR movie (<OUT_DIR>.h5)')
    return f1, f2


def mask_maps(S: Studio):
    pp = S.pp
    R0 = pp.R0_pre if pp.baseline_source == 'pre_encounter' else pp.R0_pct
    from ..spatial import plane_median_floor
    maps = {'tissue_frac': pp.tissue_frac, 'rfp_ref': pp.rfp_ref, 'rel_noise': pp.expected_noise,
            'rfp_excess': pp.rfp_excess, 'bad_sample_frac': pp.bad_sample_frac, 'sat_frac': pp.sat_frac,
            'finite_frac': pp.finite_frac, 'r0_missing': ~(R0 > 0), 'snr': pp.snr_map}
    if S.p.min_R0_frac is not None:
        maps['r0_low'] = plane_median_floor(np.asarray(R0, np.float32), S.p.min_R0_frac)
    if pp.has('coherence_map'):                        # outputs from before the coherence map lack it
        maps['coherence'] = pp.coherence_map
        maps['coherence_null95'] = pp.coherence_null95 if pp.has('coherence_null95') else None
    return maps


def mask_figure(S: Studio, z: int, reason: np.ndarray):
    pp = S.pp
    ref = pp.rfp_ref_native[z]
    b = int(pp.meta['params']['bin_hw'])
    lo, hi = np.nanpercentile(ref, [2, 99.5])
    fig = go.Figure(go.Heatmap(z=ref, colorscale='Gray', zmin=lo, zmax=hi, showscale=False,
                               hovertemplate='x=%{x} y=%{y} RFP=%{z:.0f}<extra></extra>'))
    prim = primary_reason(reason[z]).astype(float)
    tis = pp.tissue_frac[z] > 0
    prim[(prim == 0) | ~tis] = np.nan
    names = list(EXCL)
    n = len(names)
    cs = []
    for i in range(1, n + 1):          # discrete: value i -> REASON_COLORS[i]
        cs += [[(i - 1) / n, REASON_COLORS[i]], [i / n, REASON_COLORS[i]]]
    custom = np.array(names + [''])[np.nan_to_num(prim, nan=n + 1).astype(int) - 1]
    fig.add_trace(go.Heatmap(z=prim, x0=(b - 1) / 2, dx=b, y0=(b - 1) / 2, dy=b, colorscale=cs, zmin=0.5, zmax=n + 0.5,
                             opacity=0.55, showscale=False, customdata=custom,
                             hovertemplate='excluded: %{customdata}<extra></extra>'))
    valid = np.where(reason[z] == 0, 1.0, np.nan)
    fig.add_trace(go.Heatmap(z=valid, x0=(b - 1) / 2, dx=b, y0=(b - 1) / 2, dy=b,
                             colorscale=[[0, 'rgba(0,255,0,0.25)'], [1, 'rgba(0,255,0,0.25)']],
                             showscale=False, hoverinfo='skip'))
    fig.update_yaxes(autorange='reversed', scaleanchor='x', visible=False)
    fig.update_xaxes(visible=False)
    return _layout(fig, 360, title=dict(text=f'z={z}: green = valid, colours = exclusion reason', font=dict(size=12)))


def voxel_figure(S: Studio, z, y, x, modes, lp):
    pp = S.pp
    t = S.t_s()
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.3, 0.35, 0.35])
    var = {}
    if S.E is not None:
        from ..signal import voxel_variants
        var = voxel_variants(S.E, pp, z, y, x, S.p, modes=tuple(modes), lowpass_hz=lp)
        fig.add_trace(go.Scattergl(x=t, y=var['gfp'], name='GFP (bg-sub)', line=dict(color='#2ca02c', width=1)), 1, 1)
        fig.add_trace(go.Scattergl(x=t, y=var['rfp'] / np.nanmedian(var['rfp']) * np.nanmedian(var['gfp']),
                                   name='RFP (scaled)', line=dict(color='#d62728', width=1)), 1, 1)
    fig.add_trace(go.Scattergl(x=t, y=pp.ratio[:, z, y, x], name='ratio (corrected)', line=dict(width=1)), 2, 1)
    bs = np.asarray(pp.bad_sample[:, z, y, x]) > 0
    if bs.any():
        fig.add_trace(go.Scattergl(x=t[bs], y=np.full(bs.sum(), np.nanmedian(pp.ratio[:, z, y, x])), mode='markers',
                                   name='RFP-flagged', marker=dict(color='red', symbol='x', size=6)), 2, 1)
    fig.add_trace(go.Scattergl(x=t, y=pp.dRR0[:, z, y, x], name='dRR0', line=dict(color='#aaaaaa', width=1)), 3, 1)
    fig.add_trace(go.Scattergl(x=t, y=pp.dRR0_filtered[:, z, y, x], name='dRR0_filtered (stored)',
                               line=dict(color='#1f77b4', width=2)), 3, 1)
    for m in modes:
        if m in var:
            fig.add_trace(go.Scattergl(x=t, y=var[m], name=f'{m} (live)', line=dict(width=1, dash='dot')), 3, 1)
    if pp.encounter_frame is not None:
        fig.add_vline(x=t[int(pp.encounter_frame)], line=dict(color='black'))
    bad = ~pp.frame_ok
    if bad.any():
        fig.add_trace(go.Scattergl(x=t[bad], y=np.zeros(bad.sum()), mode='markers', name='bad frame',
                                   marker=dict(color='red', symbol='line-ns-open', size=10)), 3, 1)
    fig.update_xaxes(title='time (s)', row=3, col=1)
    reason = int(pp.exclude_reason[z, y, x])
    why = ', '.join(k for k, b in EXCL.items() if reason & b) or 'valid'
    return _layout(fig, 560, title=dict(text=f'voxel z={z} y={y} x={x} · RFP={pp.rfp_ref[z, y, x]:.0f} · '
                                             f'weight={pp.weight[z, y, x]:.2f} · {why}', font=dict(size=12)))


def population_figure(S: Studio):
    from ..qc import population_traces
    pp = S.pp
    prim, pct = population_traces(pp)
    t = S.t_s()
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=t, y=prim, name=f'primary ({pp.baseline_source})', line=dict(width=1.5)))
    if pp.baseline_source == 'pre_encounter':
        fig.add_trace(go.Scattergl(x=t, y=pct, name='percentile baseline', line=dict(width=1)))
    if pp.encounter_frame is not None:
        fig.add_vline(x=t[int(pp.encounter_frame)], line=dict(color='black'))
    return _layout(fig, 240, yaxis_title='mean dR/R0', xaxis_title='time (s)')


# ======================================================================== layout
def param_inputs(p: PreprocParams):
    items = []
    for f in fields(PreprocParams):
        v = getattr(p, f.name)
        cls = 'stageA' if f.name in EXTRACT_FIELDS else ''
        items.append(html.Div([html.Label(f.name + (' (stage A)' if cls else '')),
                               dcc.Input(id={'type': 'param', 'name': f.name}, value=json.dumps(v) if not isinstance(v, str) else v,
                                         debounce=True, style={'width': '95%'})], className=cls))
    return html.Div(items, className='pgrid')


def build_app(S: Studio, initial: str | None = None) -> Dash:
    app = Dash(__name__, title='Preprocess Studio', suppress_callback_exceptions=True)
    app.index_string = INDEX
    rows = S.dataset_rows()
    opts = [{'label': r['dataset'], 'value': r['out_dir']} for r in rows]
    T0 = 1
    app.layout = html.Div(id='wrap', children=[
        dcc.Store(id='token', data=0), dcc.Store(id='cursor', data=0), dcc.Store(id='voxel', data=None), dcc.Store(id='pv', data=0),
        dcc.Interval(id='tick', interval=1500),
        html.Div(className='bar', children=[
            html.B('Preprocess Studio'),
            dcc.Dropdown(id='ds', options=opts, value=initial, placeholder='dataset…', style={'minWidth': '520px'}),
            html.Button('load', id='load', className='primary'),
            html.Span(id='status', className='muted')]),
        dcc.Tabs(id='tabs', value='datasets', children=[
            dcc.Tab(label='Datasets', value='datasets', children=[
                html.Div(className='card', children=[
                    html.Span('Click a row to select it, then "load". ', className='muted'),
                    html.Button('refresh', id='ds-refresh')]),
                dash_table.DataTable(id='ds-table', data=rows, page_size=25, sort_action='native',
                                     filter_action='native',
                                     columns=[{'name': k, 'id': k} for k in (rows[0] if rows else {'dataset': 0})
                                              if k != 'out_dir'],
                                     style_cell={'fontSize': 12, 'textAlign': 'left', 'maxWidth': 380,
                                                 'overflow': 'hidden', 'textOverflow': 'ellipsis'})]),
            dcc.Tab(label='Frames', value='frames', children=[
                html.Div(className='card', children=[
                    html.Span('Click the plot to move the cursor; box-select on the traces to pick a range. ',
                              className='muted'),
                    dcc.Input(id='bad-range', placeholder='e.g. 120-135,300', debounce=True),
                    html.Button('mark bad', id='bad-add'), html.Button('unmark', id='bad-remove'),
                    html.Span(id='bad-msg', className='mono')]),
                dcc.Graph(id='frames-fig', config=PLOT_CFG),
                html.Div(className='bar', children=[html.Button('◀◀', id='c-m10'), html.Button('◀', id='c-m1'),
                                                    html.Span(id='cursor-label'), html.Button('▶', id='c-p1'),
                                                    html.Button('▶▶', id='c-p10')]),
                html.Div(className='grid2', children=[dcc.Graph(id='frame-img', config=PLOT_CFG),
                                                      dcc.Graph(id='nir-img', config=PLOT_CFG)])]),
            dcc.Tab(label='Encounter', value='encounter', children=[
                html.Div(className='card', children=[
                    html.Span('Click a trace to put the cursor on a volume (black = encounter in use, orange = '
                              'per-signal changepoints, green = baseline window). ', className='muted'),
                    html.Button('set encounter at cursor', id='enc-set', className='primary'),
                    html.Button('accept data-inferred suggestion', id='enc-accept'),
                    dcc.Input(id='enc-note', placeholder='note', debounce=True),
                    html.Div(id='enc-msg', className='mono')]),
                dcc.Graph(id='enc-fig', config=PLOT_CFG),
                html.Div(className='grid2', children=[dcc.Graph(id='enc-img', config=PLOT_CFG),
                                                      dcc.Graph(id='enc-nir', config=PLOT_CFG)])]),
            dcc.Tab(label='Mask', value='mask', children=[
                html.Div(className='grid2', children=[
                    html.Div([dcc.Slider(id='mask-z', min=0, max=1, step=1, value=0, marks=None,
                                         tooltip={'placement': 'bottom'}),
                              dcc.Graph(id='mask-fig', config=PLOT_CFG)]),
                    html.Div(className='card', children=[
                        html.B('Live thresholds (stage B voxel QC)'),
                        html.Label('min_tissue_frac'), dcc.Slider(id='m-tissue', min=0, max=1, step=0.05, value=0.5),
                        html.Label('max_rel_noise (expected per-sample dR/R noise)'),
                        dcc.Slider(id='m-noise', min=0.1, max=3, step=0.05, value=1.0),
                        html.Label('rfp_excess_k (RFP instability, MADs)'),
                        dcc.Slider(id='m-excess', min=1, max=10, step=0.5, value=4),
                        html.Label('max_bad_sample_frac'),
                        dcc.Slider(id='m-badfrac', min=0, max=1, step=0.05, value=0.2),
                        html.Label('min_finite_frac'),
                        dcc.Slider(id='m-finite', min=0, max=1, step=0.05, value=0.7),
                        html.Label('gmm_prob (0 = off)'), dcc.Slider(id='m-gmm', min=0, max=0.95, step=0.05, value=0),
                        html.Label('min_R0_frac (R0 vs its z-plane median; 0 = off)'),
                        dcc.Slider(id='m-r0frac', min=0, max=0.8, step=0.05, value=0.25),
                        html.Label('min_coherence (local coherence floor; 0 = off)'),
                        dcc.Slider(id='m-coh', min=0, max=0.8, step=0.05, value=0.15),
                        html.Label('min_snr (low-passed / residual variance; 0 = off)'),
                        dcc.Slider(id='m-snr', min=0, max=3, step=0.05, value=0.6),
                        html.Div(id='mask-counts', className='mono'),
                        html.Button('save thresholds to params.json', id='mask-save'),
                        html.Div(id='mask-msg', className='mono')])])]),
            dcc.Tab(label='Signals', value='signals', children=[
                dcc.Slider(id='sig-t', min=0, max=T0, step=1, value=0, marks=None, tooltip={'placement': 'bottom'}),
                html.Div(className='grid2', children=[
                    dcc.Graph(id='sig-img', config=PLOT_CFG),
                    html.Div(className='card', children=[
                        html.Span('Click the z-MIP to pick a voxel (z = plane of the max). ', className='muted'),
                        html.Label('z override'), dcc.Input(id='sig-z', type='number', placeholder='auto'),
                        html.Label('compare correction modes (live, this voxel)'),
                        dcc.Checklist(id='sig-modes', options=['ratio', 'ratio_static', 'regress'], value=[],
                                      inline=True),
                        html.Label('live low-pass cutoff (Hz)'), dcc.Input(id='sig-lp', type='number', value=0.3,
                                                                          step=0.05)])]),
                dcc.Graph(id='sig-voxel', config=PLOT_CFG), dcc.Graph(id='sig-pop', config=PLOT_CFG)]),
            dcc.Tab(label='Parameters', value='params', children=[
                html.Div(className='card', children=[
                    html.Span('Edit values (JSON: numbers, true/false, null, strings). Orange = stage A '
                              '(needs extract re-run). ', className='muted'),
                    html.Button('save to params.json', id='p-save'),
                    html.Label(' preview planes: '), dcc.Input(id='p-zsel', value='auto', debounce=True,
                                                                style={'width': '120px'}),
                    html.Button('preview stage B', id='p-preview'),
                    html.Button('run stage B (write)', id='p-run', className='primary'),
                    html.Button('submit Slurm: signal', id='p-slurm-b'),
                    html.Button('submit Slurm: extract+signal', id='p-slurm-ab'),
                    html.Div(id='p-msg', className='mono')]),
                html.Div(id='p-form'),
                dcc.Graph(id='p-preview-fig', config=PLOT_CFG),
                html.Div(className='card', children=[html.B('log'), html.Div(id='p-log', className='mono',
                                                                           style={'maxHeight': '320px',
                                                                                  'overflowY': 'auto'})])]),
            dcc.Tab(label='Report', value='report', children=[
                html.Button('reload report', id='rep-reload'),
                html.Iframe(id='rep', style={'width': '100%', 'height': '85vh', 'border': '0'})]),
        ]),
    ])
    _callbacks(app, S)
    return app


# ======================================================================== callbacks
def _need(S):
    return S.pp is None


def _empty(msg):
    return _layout(go.Figure(), 200, title=dict(text=msg, font=dict(size=12)))


def _callbacks(app: Dash, S: Studio):
    @app.callback(Output('ds', 'value'), Output('ds-table', 'data'),
                  Input('ds-table', 'active_cell'), Input('ds-refresh', 'n_clicks'),
                  State('ds-table', 'derived_viewport_data'), prevent_initial_call=True)
    def pick(cell, _r, view):
        if ctx.triggered_id == 'ds-refresh':
            return no_update, S.dataset_rows()
        if not cell or not view:
            return no_update, no_update
        return view[cell['row']]['out_dir'], no_update

    @app.callback(Output('status', 'children'), Output('token', 'data'), Output('mask-z', 'max'),
                  Output('sig-t', 'max'), Output('p-form', 'children'),
                  Output('m-tissue', 'value'), Output('m-noise', 'value'), Output('m-excess', 'value'),
                  Output('m-badfrac', 'value'), Output('m-finite', 'value'), Output('m-gmm', 'value'),
                  Output('m-r0frac', 'value'), Output('m-coh', 'value'), Output('m-snr', 'value'),
                  Input('load', 'n_clicks'), State('ds', 'value'), State('token', 'data'))
    def load(_n, out_dir, tok):
        if out_dir is None:
            if S.out_dir is None:
                return 'select a dataset', no_update, *([no_update] * 12)
            out_dir = S.out_dir
        try:
            msg = S.load(out_dir)
        except Exception as e:  # noqa: BLE001
            return f'load failed: {e}', no_update, *([no_update] * 12)
        p = S.p
        zmax = (S.pp.valid_mask.shape[0] - 1) if S.pp is not None else 0
        return (msg, (tok or 0) + 1, zmax, max(S.T - 1, 1), param_inputs(p),
                p.min_tissue_frac, p.max_rel_noise, p.rfp_excess_k, p.max_bad_sample_frac, p.min_finite_frac,
                p.gmm_prob or 0, p.min_R0_frac or 0, p.min_coherence or 0, p.min_snr or 0)

    # ---------------------------------------------------------------- cursor
    @app.callback(Output('cursor', 'data'),
                  Input('frames-fig', 'clickData'), Input('enc-fig', 'clickData'),
                  Input('c-m10', 'n_clicks'), Input('c-m1', 'n_clicks'), Input('c-p1', 'n_clicks'),
                  Input('c-p10', 'n_clicks'), State('cursor', 'data'), prevent_initial_call=True)
    def cursor(cf, ce, *a):
        cur = a[-1] or 0
        trig = ctx.triggered_id
        step = {'c-m10': -10, 'c-m1': -1, 'c-p1': 1, 'c-p10': 10}
        if trig in step:
            return int(np.clip(cur + step[trig], 0, max(S.T - 1, 0)))
        cd = cf if trig == 'frames-fig' else ce
        try:
            return int(round(cd['points'][0]['x']))
        except Exception:  # noqa: BLE001
            return no_update

    # ---------------------------------------------------------------- frames tab
    @app.callback(Output('frames-fig', 'figure'), Output('bad-msg', 'children'), Output('bad-range', 'value'),
                  Input('token', 'data'), Input('bad-add', 'n_clicks'), Input('bad-remove', 'n_clicks'),
                  Input('frames-fig', 'selectedData'), State('bad-range', 'value'))
    def frames_tab(_tok, _a, _r, sel, rng):
        if _need(S):
            return _empty('load a dataset with a stage-B output'), '', no_update
        trig = ctx.triggered_id
        if trig == 'frames-fig':
            if sel and sel.get('range'):
                xs = [v for k, v in sel['range'].items() if k.startswith('x')]
                if xs:
                    a, b = xs[0]
                    return no_update, '', f'{max(0, int(np.ceil(a)))}-{int(np.floor(b))}'
            return no_update, no_update, no_update
        msg = ''
        if trig in ('bad-add', 'bad-remove') and rng:
            cur = ann.set_bad_frames(S.out_dir, rng, mode='add' if trig == 'bad-add' else 'remove')
            msg = f'annotations.json updated ({len(cur)} manual frames). Re-run stage B to apply.'
        return frames_figure(S), msg, no_update

    @app.callback(Output('frame-img', 'figure'), Output('nir-img', 'figure'), Output('cursor-label', 'children'),
                  Output('enc-img', 'figure'), Output('enc-nir', 'figure'),
                  Input('cursor', 'data'), Input('token', 'data'))
    def frame_view(t, _tok):
        if _need(S):
            e = _empty('')
            return e, e, '', e, e
        f1, f2 = frame_images(S, t or 0)
        t = int(t or 0)
        lab = f' volume {t} · {S.t_s()[t]:.1f}s · ' + ('ok' if S.pp.frame_ok[t] else 'BAD')
        return f1, f2, lab, f1, f2

    # ---------------------------------------------------------------- encounter tab
    @app.callback(Output('enc-fig', 'figure'), Output('enc-msg', 'children'),
                  Input('token', 'data'), Input('enc-set', 'n_clicks'), Input('enc-accept', 'n_clicks'),
                  State('cursor', 'data'), State('enc-note', 'value'))
    def enc_tab(_tok, _s, _a, cur, note):
        if _need(S):
            return _empty('load a dataset with a stage-B output'), ''
        trig = ctx.triggered_id
        msg = ''
        if trig == 'enc-set':
            ann.save_encounter(S.out_dir, int(cur or 0), t_s=S.t_s(), behavior=S.beh, note=note or '')
            msg = f'qc/encounter.json <- volume {cur}. Re-run stage B to apply the baseline. '
        elif trig == 'enc-accept':
            sug = S.pp.meta.get('encounter_suggestion') or {}
            if sug.get('frame') is None:
                msg = 'no suggestion available'
            else:
                ann.save_encounter(S.out_dir, int(sug['frame']), t_s=S.t_s(), behavior=S.beh,
                                   note=(note or '') + ' accepted suggestion', source='manual (accepted suggestion)')
                msg = f"qc/encounter.json <- suggestion {sug['frame']}. Re-run stage B to apply. "
        enc = ann.resolve_encounter(S.out_dir, S.pp.meta.get('encounter_suggestion'))
        used = S.pp.meta['encounter']
        msg += (f"\nlabel now: {enc['frame']} ({enc['source']}) · output was built with: {used['frame']} "
                f"({used['source']}) · suggestion: {(S.pp.meta.get('encounter_suggestion') or {}).get('frame')}")
        return encounter_figure(S), msg

    # ---------------------------------------------------------------- mask tab
    @app.callback(Output('mask-fig', 'figure'), Output('mask-counts', 'children'),
                  Input('token', 'data'), Input('mask-z', 'value'), Input('m-tissue', 'value'),
                  Input('m-noise', 'value'), Input('m-excess', 'value'), Input('m-badfrac', 'value'),
                  Input('m-finite', 'value'), Input('m-gmm', 'value'), Input('m-r0frac', 'value'),
                  Input('m-coh', 'value'), Input('m-snr', 'value'))
    def mask_tab(_tok, z, tis, noise, exc, bad, fin, gmm, r0f, coh, snr):
        if _need(S):
            return _empty('load a dataset with a stage-B output'), ''
        q = PreprocParams.from_dict({**S.p.to_dict(), 'min_tissue_frac': tis, 'max_rel_noise': noise,
                                     'rfp_excess_k': exc, 'max_bad_sample_frac': bad, 'min_finite_frac': fin,
                                     'gmm_prob': gmm or None, 'min_R0_frac': r0f or None,
                                     'min_coherence': coh or None, 'min_snr': snr or None})
        S.p.min_R0_frac = q.min_R0_frac                 # mask_maps reads it for the R0 floor map
        valid, reason, info = build_valid(mask_maps(S), S.pp.bad_z, q)
        cnt = reason_counts(reason, S.pp.tissue_frac >= tis)
        n_t = int((S.pp.tissue_frac >= tis).sum())
        txt = (f'valid: {int(valid.sum())} / {n_t} tissue voxels ({100 * valid.sum() / max(n_t, 1):.1f}%)  '
               f'[stored output: {int(S.pp.valid_mask.sum())}]\n' +
               '\n'.join(f'  {k:16s} {v}' for k, v in cnt.items() if v))
        return mask_figure(S, int(z or 0), reason), txt

    @app.callback(Output('mask-msg', 'children'), Input('mask-save', 'n_clicks'),
                  State('m-tissue', 'value'), State('m-noise', 'value'), State('m-excess', 'value'),
                  State('m-badfrac', 'value'), State('m-finite', 'value'), State('m-gmm', 'value'),
                  State('m-r0frac', 'value'), State('m-coh', 'value'), State('m-snr', 'value'),
                  prevent_initial_call=True)
    def mask_save(_n, tis, noise, exc, bad, fin, gmm, r0f, coh, snr):
        S.p.update(min_tissue_frac=tis, max_rel_noise=noise, rfp_excess_k=exc, max_bad_sample_frac=bad,
                   min_finite_frac=fin, gmm_prob=gmm or None, min_R0_frac=r0f or None,
                   min_coherence=coh or None, min_snr=snr or None)
        return f'saved -> {save_dataset_params(S.out_dir, S.p)}. Re-run stage B to apply.'

    # ---------------------------------------------------------------- signals tab
    @app.callback(Output('sig-img', 'figure'), Input('sig-t', 'value'), Input('token', 'data'),
                  Input('voxel', 'data'))
    def sig_img(t, _tok, vox):
        if _need(S):
            return _empty('load a dataset with a stage-B output')
        f, _ = frame_images(S, t or 0)
        if vox:
            f.add_trace(go.Scatter(x=[vox[2]], y=[vox[1]], mode='markers',
                                   marker=dict(color='cyan', size=10, symbol='circle-open'), showlegend=False))
        return f

    @app.callback(Output('voxel', 'data'), Input('sig-img', 'clickData'), Input('sig-z', 'value'),
                  State('voxel', 'data'), prevent_initial_call=True)
    def pick_voxel(cd, zover, vox):
        if _need(S):
            return no_update
        if ctx.triggered_id == 'sig-z':
            if vox is None or zover is None:
                return no_update
            return [int(np.clip(zover, 0, S.pp.valid_mask.shape[0] - 1)), vox[1], vox[2]]
        try:
            x, y = int(cd['points'][0]['x']), int(cd['points'][0]['y'])
        except Exception:  # noqa: BLE001
            return no_update
        if zover is not None:
            z = int(zover)
        else:
            col = np.where(S.pp.valid_mask[:, y, x], S.pp.weight[:, y, x], -1)
            z = int(np.argmax(col))
        return [z, y, x]

    @app.callback(Output('sig-voxel', 'figure'), Output('sig-pop', 'figure'),
                  Input('voxel', 'data'), Input('sig-modes', 'value'), Input('sig-lp', 'value'),
                  Input('token', 'data'))
    def sig_voxel(vox, modes, lp, _tok):
        if _need(S):
            e = _empty('')
            return e, e
        pop = population_figure(S) if ctx.triggered_id in (None, 'token') else no_update
        if not vox:
            return _empty('click the z-MIP to pick a voxel'), population_figure(S)
        try:
            return voxel_figure(S, *vox, modes or [], lp), pop
        except Exception as e:  # noqa: BLE001
            return _empty(f'error: {e}'), pop

    # ---------------------------------------------------------------- params tab
    def _collect(values, ids):
        d = S.p.to_dict()
        for v, i in zip(values, ids):
            name = i['id']['name'] if isinstance(i, dict) and 'id' in i else i['name']
            d[name] = parse_field(name, v)
        q = PreprocParams.from_dict(d)
        q.validate()
        return q

    from dash import ALL

    @app.callback(Output('p-msg', 'children'),
                  Input('p-save', 'n_clicks'), Input('p-preview', 'n_clicks'), Input('p-run', 'n_clicks'),
                  Input('p-slurm-b', 'n_clicks'), Input('p-slurm-ab', 'n_clicks'),
                  State({'type': 'param', 'name': ALL}, 'value'), State({'type': 'param', 'name': ALL}, 'id'),
                  State('p-zsel', 'value'), prevent_initial_call=True)
    def params_actions(_s, _p, _r, _b, _ab, values, ids, zsel):
        if S.out_dir is None:
            return 'load a dataset first'
        try:
            q = _collect(values, ids)
        except Exception as e:  # noqa: BLE001
            return f'invalid parameters: {e}'
        trig = ctx.triggered_id
        changedA = [k for k in EXTRACT_FIELDS if getattr(q, k) != getattr(S.p, k)]
        if trig == 'p-save':
            S.p = q
            return f'saved -> {save_dataset_params(S.out_dir, q)} (non-default fields only)'
        if trig == 'p-preview':
            if S.E is None:
                return 'no extract cache; run stage A first'
            Z = S.E.array('gfp').shape[1]
            zs = (np.unique(np.linspace(0, Z - 1, 5).astype(int)).tolist() if (zsel or 'auto') == 'auto'
                  else [int(v) for v in str(zsel).split(',') if v.strip()])

            def job():
                from ..signal import run_signal
                S.preview = run_signal(S.out_dir, q, n_jobs=4, z_sel=zs, write=False, extract=S.E, behavior=S.beh)
            return S.start_job(f'preview planes {zs}', job) + ' — the plot below updates when it finishes.'
        if trig == 'p-run':
            if changedA:
                return f'stage-A fields changed ({changedA}); submit extract+signal instead'

            def job():
                from ..signal import run_signal
                save_dataset_params(S.out_dir, q)
                S.p = q
                run_signal(S.out_dir, q, n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)), extract=S.E,
                           behavior=S.beh)
                S.load(S.out_dir)
            return S.start_job('stage B (write)', job) + ' — press "load" when it finishes.'
        if trig in ('p-slurm-b', 'p-slurm-ab'):
            save_dataset_params(S.out_dir, q)
            S.p = q
            stages = 'signal' if trig == 'p-slurm-b' else 'extract,signal'
            cmd = [sys.executable, os.path.join(ANALYSIS_DIR, 'batch', 'launch_preprocess_slurm.py'),
                   '--nd2', S.out_dir + '.nd2', '--stages', stages]
            try:
                out = subprocess.run(cmd, cwd=ANALYSIS_DIR, capture_output=True, text=True, timeout=120)
                return f'$ {" ".join(cmd)}\n{out.stdout[-2000:]}{out.stderr[-2000:]}'
            except Exception as e:  # noqa: BLE001
                return f'submit failed: {e}'
        return no_update

    @app.callback(Output('p-log', 'children'), Output('p-preview-fig', 'figure'), Output('pv', 'data'),
                  Input('tick', 'n_intervals'), State('pv', 'data'))
    def log_tick(_n, pv):
        txt = S.log.text()
        state = (f'[job running: {S.job.name}]\n' if S.job is not None and S.job.is_alive() else '')
        cur = id(S.preview) if S.preview is not None else 0
        fig = _preview_fig(S) if cur != (pv or 0) else no_update
        return state + (txt[-6000:] if txt else '(no jobs yet)'), fig, cur

    # ---------------------------------------------------------------- report tab
    @app.callback(Output('rep', 'srcDoc'), Input('rep-reload', 'n_clicks'), Input('token', 'data'))
    def report(_n, _tok):
        if S.out_dir is None:
            return '<p>load a dataset</p>'
        path = os.path.join(io.qc_dir(S.out_dir), 'report.html')
        if not os.path.exists(path):
            return '<p>no report yet (run stage B)</p>'
        return open(path).read()


def _preview_fig(S: Studio):
    r = S.preview
    if r is None:
        return _empty('no preview yet')
    from ..qc import population_traces, qc_checks
    prim, pct = population_traces(r)
    t = r.t_s
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=t, y=prim, name='preview: primary'))
    fig.add_trace(go.Scattergl(x=t, y=pct, name='preview: percentile'))
    if S.pp is not None:
        from ..qc import population_traces as pt
        sp, _ = pt(S.pp)
        fig.add_trace(go.Scattergl(x=t, y=sp, name='stored output (all planes)', line=dict(dash='dot')))
    checks = ' | '.join(f'{s}: {m}' for s, m in qc_checks(r)[:4])
    return _layout(fig, 300, title=dict(text=f'preview on planes {r.meta["z_index"]} — {checks}', font=dict(size=11)))


def serve(ds=None, port=None, datasets_file=None, host='0.0.0.0'):
    """Build and run the Studio; ``ds`` (Dataset / nd2 / OUT_DIR) is preselected."""
    from . import default_port, find_free_port, port_is_free
    from ...common.paths import DATASETS_TXT
    port = port or default_port() + 10
    if not port_is_free(port, '127.0.0.1'):
        port = find_free_port(port + 1)
    S = Studio(str(datasets_file or DATASETS_TXT))
    initial = io.out_dir_from(ds) if ds is not None else None
    if initial:
        print(S.load(initial))
    app = build_app(S, initial)
    node = os.uname().nodename
    print(f'\nPreprocess Studio on http://{node}:{port}\n'
          f'tunnel from your laptop:  ssh -L {port}:{node}:{port} {os.environ.get("USER", "user")}@<login-host>\n'
          f'then open http://localhost:{port}\n', flush=True)
    app.run(host=host, port=port, debug=False)
    return 0


def main():
    import argparse
    from ...common.paths import DATASETS_TXT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nd2', help='dataset to preselect (nd2 path or OUT_DIR)')
    ap.add_argument('--datasets', default=str(DATASETS_TXT))
    ap.add_argument('--port', type=int, default=None)
    ap.add_argument('--host', default='0.0.0.0')
    a = ap.parse_args()
    serve(a.nd2, port=a.port, datasets_file=a.datasets, host=a.host)


if __name__ == '__main__':
    main()
