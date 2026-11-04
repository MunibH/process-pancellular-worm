# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/qc/app.py
# Verbatim legacy code; reads processed stages .npz + nir h5 (Dash QC app). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Dash front-end: 3 synchronised MIPs + NIR behaviour movie + traces + behaviour.

Design notes
------------
* Figures are built ONCE; every interaction sends a `Patch()` that touches only
  `data[0].source` / `layout.shapes`, so the wire payload is one small JPEG.
* Layout is CSS grid -> the browser reflows; controls never overlap the plots,
  whatever the font size / window size / DPI.
* Clicking any MIP sets the full (z,y,x) cursor: the two in-plane coords come
  from the click, the missing one from the current slider (or argmax-Z).
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from . import render as R
from .session import VIEWS, VIEW_LABEL, VIEW_AXES, QCSession

# ── compact, overlap-proof CSS ────────────────────────────────────────────
_CSS = """
:root { --fs: 12px; --pad: 6px; }
body { margin:0; font-family: ui-sans-serif, system-ui, sans-serif; font-size: var(--fs);
       background:#111417; color:#e8e8e8; }
#root { display:grid; grid-template-columns: 250px minmax(0,1fr); height:100vh; }
#side { padding:var(--pad); overflow-y:auto; border-right:1px solid #2a2f35; }
#main { display:grid; grid-template-rows: minmax(0,1.25fr) auto minmax(0,1fr);
        gap:var(--pad); padding:var(--pad); overflow:hidden; min-width:0; }
#views { display:grid; grid-template-columns: repeat(2, minmax(0,1fr));
         grid-template-rows: repeat(2, minmax(0,1fr)); gap:var(--pad); min-height:0; }
#views > div { min-width:0; min-height:0; }
#bottom { display:grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr);
          gap:var(--pad); min-height:0; }
.row { display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-bottom:6px; }
.lbl { font-size:11px; opacity:.75; }
button { font-size:11px; padding:2px 7px; background:#20252b; color:#e8e8e8;
         border:1px solid #333b44; border-radius:4px; cursor:pointer; }
button:hover { background:#2b323a; }
.hidden { display:none; }
.status { font-size:11px; font-family:ui-monospace,monospace; white-space:pre-wrap;
          background:#181c21; border:1px solid #262c33; border-radius:4px; padding:4px; }
.js-plotly-plot .plotly .modebar { transform: scale(.8); transform-origin: top right; }
"""

_INDEX = """<!DOCTYPE html><html><head>{%metas%}<title>NIR/confocal QC</title>
{%favicon%}{%css%}<style>""" + _CSS + """</style></head>
<body><div id="root-wrap">{%app_entry%}</div><footer>{%config%}{%scripts%}{%renderer%}</footer>
</body></html>"""

_GRAPH_CFG = dict(displaylogo=False, scrollZoom=True,
                  modeBarButtonsToAdd=["drawclosedpath", "drawrect", "eraseshape"],
                  modeBarButtonsToRemove=["select2d", "lasso2d", "autoScale2d"])


# ── figure skeletons ──────────────────────────────────────────────────────
def _image_fig(title, rows, cols, aspect):
    fig = go.Figure(go.Image(source="", x0=0, y0=0, dx=1, dy=1, hoverinfo="x+y"))
    fig.update_layout(
        margin=dict(l=2, r=2, t=18, b=2), template="plotly_dark",
        title=dict(text=title, font=dict(size=11), x=0.01, y=0.99),
        dragmode="pan", uirevision="keep", newshape=dict(line=dict(color="cyan", width=1)),
        xaxis=dict(visible=False, range=[0, cols], constrain="domain"),
        yaxis=dict(visible=False, range=[rows, 0], scaleanchor="x",
                   scaleratio=float(aspect), constrain="domain"),
    )
    return fig


def _line_fig(title, height=None):
    fig = go.Figure()
    fig.update_layout(margin=dict(l=40, r=6, t=20, b=28), template="plotly_dark",
                      title=dict(text=title, font=dict(size=11), x=0.01, y=0.98),
                      uirevision="keep", showlegend=False, hovermode="x unified")
    return fig


def _cursor_shapes(x, color="#ff4d4d", dash="solid", x2=None, color2="#ffd166"):
    sh = [dict(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=1,
               line=dict(color=color, width=1, dash=dash))]
    if x2 is not None:
        sh.append(dict(type="line", xref="x", yref="paper", x0=x2, x1=x2, y0=0, y1=1,
                       line=dict(color=color2, width=1, dash="dash")))
    return sh


def _cross_shapes(row, col, rows, cols, color="#ff4d4d"):
    ln = dict(color=color, width=1)
    return [dict(type="line", x0=0, x1=cols, y0=row, y1=row, line=ln),
            dict(type="line", x0=col, x1=col, y0=0, y1=rows, line=ln)]


# ── app factory ───────────────────────────────────────────────────────────
def build_app(s: QCSession, cmap="viridis", quality=80, slider_updatemode="drag"):
    stage_names = list(s.stages)
    stage0 = stage_names[0]
    v0, v1 = s.auto_clim(stage0, "z")

    app = Dash(__name__, title="NIR/confocal QC", update_title=None)
    app.index_string = _INDEX

    def gdiv(gid, view):
        rows, cols = s.view_shape(view)
        return html.Div(dcc.Graph(id=gid, figure=_image_fig(VIEW_LABEL[view], rows, cols,
                                                            s.view_aspect(view)),
                                  config=_GRAPH_CFG, style={"height": "100%"},
                                  responsive=True))

    side = html.Div(id="side", children=[
        html.Div("stage", className="lbl"),
        dcc.Dropdown(stage_names, stage0, id="stage", clearable=False,
                     style={"fontSize": "11px", "color": "#111"}),
        html.Div("projection", className="lbl"),
        dcc.RadioItems(["max", "mean"], "max", id="reduce", inline=True,
                       inputStyle={"marginRight": "3px", "marginLeft": "6px"}),
        html.Hr(),
        html.Div("colour limits", className="lbl"),
        dcc.RangeSlider(id="clim", min=v0, max=v1, value=[v0, v1], step=(v1 - v0) / 500,
                        tooltip={"placement": "bottom", "always_visible": False},
                        marks=None, updatemode="drag"),
        html.Div(className="row", children=[
            dcc.Input(id="clim-lo", type="number", value=round(v0, 5), debounce=True,
                      style={"width": "70px", "fontSize": "11px"}),
            dcc.Input(id="clim-hi", type="number", value=round(v1, 5), debounce=True,
                      style={"width": "70px", "fontSize": "11px"}),
            html.Button("auto", id="btn-auto"),
            html.Button("full", id="btn-full"),
        ]),
        html.Div(className="row", children=[
            html.Span("pct", className="lbl"),
            dcc.Input(id="pct-lo", type="number", value=2, style={"width": "48px"}),
            dcc.Input(id="pct-hi", type="number", value=99.5, style={"width": "56px"}),
        ]),
        html.Div("colormap", className="lbl"),
        dcc.Dropdown(["gray", "viridis", "magma", "inferno", "turbo", "RdBu_r"], cmap,
                     id="cmap", clearable=False, style={"fontSize": "11px", "color": "#111"}),
        html.Div(className="row", children=[
            dcc.Checklist([{"label": " mask outline", "value": "mask"},
                           {"label": " link clim across views", "value": "link"}],
                          ["mask", "link"], id="opts"),
        ]),
        html.Hr(),
        html.Div("Z (for in-plane views / voxel picks)", className="lbl"),
        dcc.Slider(0, max(s.Z - 1, 1), 1, value=s.Z // 2, id="zslider", marks=None,
                   tooltip={"placement": "bottom", "always_visible": True},
                   updatemode=slider_updatemode),
        html.Div(className="row", children=[
            html.Button("+ point", id="btn-addpoint"),
            html.Button("undo", id="btn-undo"),
            html.Button("clear", id="btn-clear"),
            html.Button("Z×t", id="btn-zt"),
        ]),
        html.Div(className="row", children=[
            html.Button("save session", id="btn-save"),
            html.Button("export CSV", id="btn-csv"),
        ]),
        html.Hr(),
        html.Div("ENCOUNTER (food contact)", className="lbl"),
        dcc.Input(id="enc-note", placeholder="note…", debounce=True,
                  style={"width": "100%", "fontSize": "11px"}),
        html.Div(className="row", children=[
            html.Button("mark here", id="btn-encounter"),
            html.Button("save", id="btn-encounter-save"),
            html.Button("goto", id="btn-encounter-goto"),
        ]),
        html.Div(id="enc-status", className="status", children="unset"),
        html.Hr(),
        html.Div("NIR ↔ confocal nudge (frames)", className="lbl"),
        dcc.Input(id="nir-offset", type="number", value=0, step=1, debounce=True,
                  style={"width": "70px", "fontSize": "11px"}),
        html.Div("jpeg quality", className="lbl"),
        dcc.Slider(40, 95, 5, value=quality, id="quality", marks=None,
                   tooltip={"placement": "bottom"}),
        html.Div(id="pick-status", className="status"),
    ])

    main = html.Div(id="main", children=[
        html.Div(id="views", children=[
            gdiv("g-z", "z"), gdiv("g-y", "y"), gdiv("g-x", "x"),
            html.Div(dcc.Graph(id="g-nir", figure=_image_fig("NIR behaviour", 1, 1, 1.0),
                               config=_GRAPH_CFG, style={"height": "100%"}, responsive=True)),
        ]),
        html.Div(className="row", children=[
            html.Button("◀◀", id="btn-back10"), html.Button("◀", id="btn-back"),
            html.Button("▶", id="btn-play"), html.Button("▶", id="btn-fwd"),
            html.Button("▶▶", id="btn-fwd10"),
            html.Div(dcc.Slider(0, max(s.n_volumes - 1, 1), 1, value=0, id="frame",
                                marks=None, updatemode=slider_updatemode,
                                tooltip={"placement": "bottom", "always_visible": True}),
                     style={"flex": "1 1 300px", "minWidth": "200px"}),
            dcc.Input(id="frame-num", type="number", value=0, step=1, debounce=True,
                      style={"width": "70px", "fontSize": "11px"}),
            dcc.Dropdown([2, 5, 10, 20, 30], 10, id="rate", clearable=False,
                         style={"width": "80px", "fontSize": "11px", "color": "#111"}),
            html.Div(id="clock", className="status", style={"minWidth": "260px"}),
        ]),
        html.Div(id="bottom", children=[
            html.Div(dcc.Graph(id="g-traces", figure=_line_fig("picked traces"),
                               config=dict(displaylogo=False), style={"height": "100%"},
                               responsive=True)),
            html.Div(dcc.Graph(id="g-behav", figure=_line_fig("behaviour"),
                               config=dict(displaylogo=False), style={"height": "100%"},
                               responsive=True)),
        ]),
        dcc.Interval(id="tick", interval=100, disabled=True),
        dcc.Store(id="cursor", data={"z": s.Z // 2, "y": s.H // 2, "x": s.W // 2}),
        dcc.Store(id="picks-version", data=0),
        dcc.Store(id="keys-bound", data=""),
    ])

    app.layout = html.Div(id="root", children=[side, main])

    # ── keyboard shortcuts (bound once, client-side) ──────────────────────
    app.clientside_callback(
        """function(_){
            if (window.__qcKeys) return "bound";
            window.__qcKeys = true;
            const click = id => { const e = document.getElementById(id); if (e) e.click(); };
            document.addEventListener("keydown", ev => {
                const tag = (ev.target.tagName||"").toLowerCase();
                if (tag === "input" || tag === "textarea") return;
                const m = {ArrowRight:["btn-fwd","btn-fwd10"], ArrowLeft:["btn-back","btn-back10"]};
                if (m[ev.key]) { click(m[ev.key][ev.shiftKey?1:0]); ev.preventDefault(); return; }
                if (ev.key === " ") { click("btn-play"); ev.preventDefault(); return; }
                if (ev.key === "p") click("btn-addpoint");
                if (ev.key === "e") click("btn-encounter");
                if (ev.key === "u") click("btn-undo");
                if (ev.key === "s") click("btn-save");
            });
            return "bound";
        }""",
        Output("keys-bound", "data"), Input("tick", "id"))

    # ── frame navigation (buttons + interval + numeric box) ───────────────
    @app.callback(Output("frame", "value"), Output("frame-num", "value"),
                  Input("btn-fwd", "n_clicks"), Input("btn-back", "n_clicks"),
                  Input("btn-fwd10", "n_clicks"), Input("btn-back10", "n_clicks"),
                  Input("tick", "n_intervals"), Input("frame-num", "value"),
                  Input("btn-encounter-goto", "n_clicks"),
                  State("frame", "value"), prevent_initial_call=True)
    def nav(_f, _b, _f10, _b10, _tick, num, _goto, cur):
        n = s.n_volumes
        t = int(cur or 0)
        trig = ctx.triggered_id
        if trig == "btn-fwd" or trig == "tick":  t += 1
        elif trig == "btn-back":                 t -= 1
        elif trig == "btn-fwd10":                t += 10
        elif trig == "btn-back10":               t -= 10
        elif trig == "frame-num":                t = int(num or 0)
        elif trig == "btn-encounter-goto" and s.encounter:
            t = s.encounter.confocal_volume
        t = int(t % n) if trig == "tick" else int(np.clip(t, 0, n - 1))
        return t, t

    @app.callback(Output("tick", "disabled"), Output("btn-play", "children"),
                  Output("tick", "interval"),
                  Input("btn-play", "n_clicks"), Input("rate", "value"),
                  State("tick", "disabled"), prevent_initial_call=True)
    def play(_n, rate, disabled):
        interval = int(1000 / max(float(rate or 10), 1))
        if ctx.triggered_id == "rate":
            return no_update, no_update, interval
        return (not disabled), ("▶" if not disabled is False else "❚❚") if False else ("❚❚" if disabled else "▶"), interval

    # ── clim controls ─────────────────────────────────────────────────────
    @app.callback(Output("clim", "value"), Output("clim", "min"), Output("clim", "max"),
                  Output("clim", "step"), Output("clim-lo", "value"), Output("clim-hi", "value"),
                  Input("btn-auto", "n_clicks"), Input("btn-full", "n_clicks"),
                  Input("stage", "value"), Input("clim-lo", "value"), Input("clim-hi", "value"),
                  Input("clim", "value"), Input("pct-lo", "value"), Input("pct-hi", "value"),
                  State("reduce", "value"))
    def clim_ctl(_a, _f, stage, lo, hi, rng, plo, phi, reduce):
        trig = ctx.triggered_id
        m = s.mip(stage, "z", reduce)
        full = R.robust_clim(m, 0, 100)
        if trig == "clim":
            lo_, hi_ = rng
        elif trig in ("clim-lo", "clim-hi"):
            lo_, hi_ = float(lo), float(hi)
        elif trig == "btn-full":
            lo_, hi_ = full
        else:                                   # auto / stage change / percentiles
            lo_, hi_ = s.auto_clim(stage, "z", float(plo or 2), float(phi or 99.5), reduce)
        span = max(full[1] - full[0], 1e-9)
        return ([lo_, hi_], full[0], full[1], span / 500,
                round(float(lo_), 6), round(float(hi_), 6))

    # ── cursor from clicks on any MIP ─────────────────────────────────────
    @app.callback(Output("cursor", "data"),
                  Input("g-z", "clickData"), Input("g-y", "clickData"),
                  Input("g-x", "clickData"), Input("zslider", "value"),
                  State("cursor", "data"), State("stage", "value"), State("frame", "value"),
                  prevent_initial_call=True)
    def set_cursor(cz, cy, cx, zval, cur, stage, t):
        cur = dict(cur or {})
        trig = ctx.triggered_id
        if trig == "zslider":
            cur["z"] = int(zval); return cur
        data = {"g-z": cz, "g-y": cy, "g-x": cx}[trig]
        if not data or not data.get("points"):
            return no_update
        p = data["points"][0]
        col, row = int(round(p["x"])), int(round(p["y"]))
        view = {"g-z": "z", "g-y": "y", "g-x": "x"}[trig]
        r_ax, c_ax = VIEW_AXES[view]
        cur[r_ax], cur[c_ax] = row, col
        if view == "z":                          # infer Z from the brightest voxel
            cur["z"] = s.best_z(stage, t, row, col)
        return cur

    @app.callback(Output("zslider", "value"), Input("cursor", "data"),
                  prevent_initial_call=True)
    def sync_z(cur):
        return int(cur["z"])

    # ── the hot path: image updates via Patch ─────────────────────────────
    @app.callback(Output("g-z", "figure"), Output("g-y", "figure"), Output("g-x", "figure"),
                  Output("g-nir", "figure"), Output("clock", "children"),
                  Input("frame", "value"), Input("stage", "value"), Input("reduce", "value"),
                  Input("clim", "value"), Input("cmap", "value"), Input("opts", "value"),
                  Input("quality", "value"), Input("cursor", "data"), Input("nir-offset", "value"))
    def draw(t, stage, reduce, clim, cmap, opts, quality, cur, noff):
        t = int(t or 0)
        s.nir_offset = int(noff or 0)
        lo, hi = float(clim[0]), float(clim[1])
        show_mask = "mask" in (opts or [])
        link = "link" in (opts or [])
        out = []
        for view, gid in zip(VIEWS, ("g-z", "g-y", "g-x")):
            rows, cols = s.view_shape(view)
            img = s.frame_image(stage, view, t, reduce)
            vlo, vhi = (lo, hi) if link else s.auto_clim(stage, view, reduce=reduce) if False else (lo, hi)
            fy = max(1, int(round(8 / max(rows / max(cols, 1) * 8, 1)))) if view != "z" else 1
            uri = R.render(img, vlo, vhi, cmap=cmap, quality=int(quality),
                           overlay=s.mask_overlay(view) if show_mask else None)
            r_ax, c_ax = VIEW_AXES[view]
            pat = Patch()
            pat["data"][0]["source"] = uri
            pat["layout"]["shapes"] = _cross_shapes(cur[r_ax], cur[c_ax], rows, cols)
            pat["layout"]["title"]["text"] = (
                f"{VIEW_LABEL[view]}   {stage}  t={t}  "
                f"(z={cur['z']}, y={cur['y']}, x={cur['x']})")
            out.append(pat)

        # ---- NIR panel -------------------------------------------------
        nir_pat = Patch()
        clock = f"vol {t}/{s.n_volumes - 1}   t={s.confocal_time[t]:.2f}s"
        if s.nir is not None:
            ni = s.nir_index_for_volume(t)
            raw = s.raw_nir_frame(ni) if ni is not None else t
            frame = s.nir.frame(raw)
            nlo, nhi = s.nir.clim
            nir_pat["data"][0]["source"] = R.render(frame, nlo, nhi, cmap="gray",
                                                    quality=int(quality))
            nir_pat["layout"]["xaxis"]["range"] = [0, frame.shape[1]]
            nir_pat["layout"]["yaxis"]["range"] = [frame.shape[0], 0]
            nir_pat["layout"]["title"]["text"] = f"NIR  raw frame {raw}  (nir idx {ni})"
            clock += f"   |   nir idx {ni}  raw {raw}"
            if s.nir_time is not None and ni is not None:
                clock += f"  t={s.nir_time[ni]:.2f}s"
        return (*out, nir_pat, clock)

    # ── picks ─────────────────────────────────────────────────────────────
    @app.callback(Output("picks-version", "data"), Output("pick-status", "children"),
                  Input("btn-addpoint", "n_clicks"), Input("btn-undo", "n_clicks"),
                  Input("btn-clear", "n_clicks"), Input("btn-save", "n_clicks"),
                  Input("btn-csv", "n_clicks"),
                  Input("g-z", "relayoutData"), Input("g-y", "relayoutData"),
                  Input("g-x", "relayoutData"),
                  State("cursor", "data"), State("stage", "value"),
                  State("picks-version", "data"), prevent_initial_call=True)
    def picks(_a, _u, _c, _s, _csv, rz, ry, rx, cur, stage, version):
        trig = ctx.triggered_id
        msg = ""
        if trig == "btn-addpoint":
            p = s.add_voxel(stage, cur["z"], cur["y"], cur["x"])
            msg = f"+ {p.name} @ z{p.zyx[0]} y{p.zyx[1]} x{p.zyx[2]} [{stage}]"
        elif trig == "btn-undo":
            s.undo_pick(); msg = "undo"
        elif trig == "btn-clear":
            s.clear_picks(); msg = "cleared"
        elif trig == "btn-save":
            return version, f"saved -> {s.save_session()}"
        elif trig == "btn-csv":
            return version, f"saved -> {s.export_traces_csv()}"
        else:                                    # a drawn shape -> ROI
            view = {"g-z": "z", "g-y": "y", "g-x": "x"}[trig]
            data = {"g-z": rz, "g-y": ry, "g-x": rx}[trig] or {}
            shapes = data.get("shapes") or []
            if not shapes:
                return no_update, no_update
            rows, cols = s.view_shape(view)
            mask, verts = _mask_from_shape(shapes[-1], rows, cols)
            if mask is None or mask.sum() == 0:
                return no_update, "empty ROI"
            p = s.add_roi(stage, view, mask, verts)
            msg = f"+ {p.name} ({int(mask.sum())} px on {view}-MIP) [{stage}]"
        lines = [f"{p.name:>8s} {p.kind:5s} {p.stage}" for p in s.picks]
        return (version or 0) + 1, msg + "\n" + "\n".join(lines[-10:])

    @app.callback(Output("g-traces", "figure"), Input("picks-version", "data"),
                  Input("frame", "value"))
    def traces(_v, t):
        if not s.picks:
            f = _line_fig("picked traces — click a MIP then '+ point' (or draw an ROI)")
            f.update_layout(shapes=_cursor_shapes(t))
            return f
        n = len(s.picks)
        fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                            subplot_titles=[f"{p.name} [{p.stage}]" for p in s.picks])
        ct = s.confocal_time
        for i, p in enumerate(s.picks, start=1):
            x = ct[:len(p.trace)] if len(ct) >= len(p.trace) else np.arange(len(p.trace)) / s.fps
            fig.add_trace(go.Scattergl(x=x, y=p.trace, mode="lines",
                                       line=dict(color=p.color, width=1), name=p.name),
                          row=i, col=1)
        enc = s.encounter.confocal_time_s if s.encounter else None
        fig.update_layout(template="plotly_dark", showlegend=False,
                          margin=dict(l=42, r=6, t=18, b=26), uirevision="keep",
                          shapes=_cursor_shapes(ct[int(t)], x2=enc),
                          title=dict(text="picked traces", font=dict(size=11), x=0.01))
        fig.update_annotations(font_size=10)
        fig.update_xaxes(title_text="time (s)", row=n, col=1)
        return fig

    @app.callback(Output("g-behav", "figure"), Input("picks-version", "data"),
                  Input("frame", "value"))
    def behaviour(_v, t):
        b = s.behavior
        ct = s.confocal_time
        enc = s.encounter.confocal_time_s if s.encounter else None
        if b is None:
            f = _line_fig("behaviour (no BehaviorData supplied)")
            f.update_layout(shapes=_cursor_shapes(ct[int(t)], x2=enc))
            return f
        panels = b.panels()                       # see aggregate.py edit below
        rows = len(panels) + 1
        fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                            row_heights=[1] * len(panels) + [1.6],
                            subplot_titles=[p[0] for p in panels] + ["body angle kymograph"])
        for i, (name, x, y) in enumerate(panels, start=1):
            fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", line=dict(width=1)), row=i, col=1)
        km = np.asarray(b.angle_matrix_confocal, float)
        fig.add_trace(go.Heatmap(z=km.T, x=ct[:km.shape[0]], colorscale="RdBu",
                                 zmid=0, showscale=False), row=rows, col=1)
        fig.update_layout(template="plotly_dark", showlegend=False, uirevision="keep",
                          margin=dict(l=42, r=6, t=18, b=26),
                          shapes=_cursor_shapes(ct[int(t)], x2=enc))
        fig.update_annotations(font_size=10)
        fig.update_xaxes(title_text="time (s)", row=rows, col=1)
        return fig

    # ── encounter ─────────────────────────────────────────────────────────
    @app.callback(Output("enc-status", "children"),
                  Input("btn-encounter", "n_clicks"), Input("btn-encounter-save", "n_clicks"),
                  State("frame", "value"), State("enc-note", "value"),
                  prevent_initial_call=True)
    def encounter(_m, _s, t, note):
        if ctx.triggered_id == "btn-encounter":
            e = s.set_encounter(volume=int(t), note=note or "")
            return (f"volume  {e.confocal_volume}\nnir idx {e.nir_index}\n"
                    f"nir raw {e.nir_frame_raw}\nt_conf  {e.confocal_time_s:.2f}s\n"
                    f"t_nir   {e.nir_time_s:.2f}s\n(press 'save' to write JSON)")
        if s.encounter is None:
            return "nothing marked yet"
        return f"written ->\n{s.save_encounter()}"

    # ── Z x t heatmap for the last pick (opens a modal-less extra figure) ──
    @app.callback(Output("g-traces", "figure", allow_duplicate=True),
                  Input("btn-zt", "n_clicks"), State("cursor", "data"),
                  State("stage", "value"), prevent_initial_call=True)
    def zt(_n, cur, stage):
        zt = s.zt_matrix(stage, cur["y"], cur["x"])
        if zt is None:
            return no_update
        fig = go.Figure(go.Heatmap(z=zt, x=s.confocal_time[:zt.shape[1]], colorscale="Viridis"))
        fig.update_layout(template="plotly_dark", margin=dict(l=42, r=6, t=20, b=26),
                          title=dict(text=f"{stage}: Z×t at (y={cur['y']}, x={cur['x']})",
                                     font=dict(size=11), x=0.01),
                          xaxis_title="time (s)", yaxis_title="Z", uirevision="keep")
        return fig

    return app


def _mask_from_shape(shape, rows, cols):
    """Boolean mask from a plotly drawn rect or closed path."""
    from matplotlib.path import Path as MplPath
    if shape.get("type") == "rect":
        x0, x1 = sorted([shape["x0"], shape["x1"]])
        y0, y1 = sorted([shape["y0"], shape["y1"]])
        verts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    else:
        import re
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", shape.get("path", ""))]
        if len(nums) < 6:
            return None, None
        verts = [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]
    yy, xx = np.mgrid[0:rows, 0:cols]
    inside = MplPath(verts).contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
    return inside.reshape(rows, cols), verts


import atexit
import errno
import os
import socket
import threading

# port -> _AppServer, so re-running the launch cell doesn't leak servers.
_SERVERS: dict[int, "_AppServer"] = {}


def default_port(base: int = 8050, span: int = 900) -> int:
    """Per-user default so multiple people on one login node don't collide."""
    return base + (os.getuid() % span)


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sk.bind((host, int(port)))
            return True
        except OSError as e:
            if e.errno in (errno.EADDRINUSE, errno.EACCES):
                return False
            raise


def find_free_port(start: int, host: str = "127.0.0.1", tries: int = 60) -> int:
    for p in range(int(start), int(start) + tries):
        if port_is_free(p, host):
            return p
    raise RuntimeError(f"no free port in [{start}, {start + tries})")


def is_our_app(port: int, host: str = "127.0.0.1", timeout: float = 0.75) -> bool:
    """True if a live Dash app is already answering on this port."""
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://{host}:{port}/_dash-layout", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


class _AppServer:
    """Werkzeug server we own, so it can be stopped/replaced from the notebook."""

    def __init__(self, app, host, port):
        from werkzeug.serving import make_server
        import logging
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        self.app, self.host, self.port = app, host, int(port)
        self._srv = make_server(host, self.port, app.server, threaded=True)
        self._thread = threading.Thread(target=self._srv.serve_forever,
                                        name=f"qc-dash-{self.port}", daemon=True)

    @property
    def url(self):
        return f"http://{self.host}:{self.port}"

    def start(self):
        self._thread.start()
        _SERVERS[self.port] = self
        return self

    def stop(self):
        try:
            self._srv.shutdown()
            self._srv.server_close()
        finally:
            self._thread.join(timeout=3)
            _SERVERS.pop(self.port, None)


def stop_all():
    for srv in list(_SERVERS.values()):
        srv.stop()


atexit.register(stop_all)


def launch(session, port=None, host="127.0.0.1", debug=False, open_browser=False,
           on_conflict="next", **kw):
    """Serve the QC app and return the server handle (`.url`, `.stop()`).

    port        : None -> per-user default (8050 + uid % 900), then scan upward.
    on_conflict : 'next'    -> silently move to the next free port
                  'replace' -> stop a server *we* own on that port and rebind
                  'raise'   -> raise a readable RuntimeError

    Bypasses dash's jupyter integration on purpose: `app.run(jupyter_mode=...)`
    routes through werkzeug's CLI helper, which calls sys.exit(1) on EADDRINUSE.
    Inside IPython that surfaces as SystemExit plus an ultratb formatting crash
    ("'tuple' object has no attribute 'f_lineno'") that hides the real cause.
    """
    port = default_port() if port is None else int(port)

    if port in _SERVERS:
        if on_conflict == "replace":
            _SERVERS[port].stop()
        else:
            old = _SERVERS[port]
            print(f"[qc] reusing server already running at {old.url}")
            return old

    if not port_is_free(port, host):
        who = "a live Dash app" if is_our_app(port, host) else "another process"
        if on_conflict == "raise":
            raise RuntimeError(
                f"port {port} is held by {who}. Debug with:  ss -ltnp | grep :{port}\n"
                f"Then kill it, or pass port=<other>, or on_conflict='next'.")
        new_port = find_free_port(port + 1, host)
        print(f"[qc] port {port} busy ({who}); using {new_port} instead")
        port = new_port

    app = build_app(session, **kw)
    srv = _AppServer(app, host, port).start()
    print(f"[qc] {srv.url}\n"
          f"[qc] VS Code Remote-SSH forwards this automatically -- ctrl-click the URL.\n"
          f"[qc] manual tunnel:  ssh -L {port}:localhost:{port} {os.environ.get('USER','user')}@<host>\n"
          f"[qc] stop with:      srv.stop()   (or nir.qc.app.stop_all())")
    if open_browser:
        import webbrowser
        webbrowser.open(srv.url)
    return srv