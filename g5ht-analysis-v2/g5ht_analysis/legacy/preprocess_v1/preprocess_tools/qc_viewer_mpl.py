# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/preprocess_tools/qc_viewer_mpl.py
# Verbatim legacy code; reads v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Interactive matplotlib/ipympl GUIs for walking through preprocessing pipeline outputs:
scrubbing through frames/Z/pipeline-stage, clicking voxels, and drawing polygon ROIs to inspect
their time series (single-Z or Z-projected). For manual QC/validation; mirrors the GUI style in
plot_utils.py but generalizes across pipeline stages (raw/ratio/dRR0/dRR0_filtered/mask/...).

Requires `%matplotlib widget` in the notebook for interactivity (sliders/buttons/click/ROI
drawing are inert on the static inline backend).
"""
import json
import os
from datetime import datetime
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons, PolygonSelector, TextBox


_PICK_COLORS = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple',
                'tab:brown', 'tab:pink', 'tab:olive', 'tab:cyan', 'gold']


def _project(arr, z_mode, z_index):
    """Reduce a (Z,H,W) or (T,Z,H,W) array to (H,W)/(T,H,W) per z_mode ('single'/'mean'/'max')."""
    z_axis = 0 if arr.ndim == 3 else 1
    if z_mode == 'single':
        return arr[z_index] if arr.ndim == 3 else arr[:, z_index]
    if z_mode == 'mean':
        return np.nanmean(arr, axis=z_axis)
    if z_mode == 'max':
        return np.nanmax(arr, axis=z_axis)
    raise ValueError(f"z_mode must be 'single'/'mean'/'max', got {z_mode!r}")


def _roi_mask_from_verts(verts, H, W):
    """Boolean (H,W) mask of pixel centers falling inside the polygon verts (x,y)."""
    yy, xx = np.mgrid[0:H, 0:W]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    inside = MplPath(verts).contains_points(pts)
    return inside.reshape(H, W)


class VolumeExplorer:
    """Scrub through any number of (T,Z,H,W)/(Z,H,W) 'stages' of the preprocessing pipeline,
    click voxels or draw polygon ROIs, and inspect their time series (single-Z or Z-projected).
    All stages must share the same (Z,H,W) spatial grid (see launch_explorer/launch_raw_explorer
    for why raw and final-processed data are kept in separate instances -- spatial binning means
    they don't share a grid).

    Picks (voxel clicks / confirmed ROIs) capture the stage + Z-mode that was active when they
    were made -- switch stages first, then re-pick the same spot, to compare stages.

    Parameters
    ----------
    stages : dict[str, np.ndarray]
        Each value is (T,Z,H,W) (time-varying) or (Z,H,W) (static, e.g. a mask/reliability map).
    fps : float
        Volume rate, used for the trace plot's time axis.
    valid_mask : (Z,H,W) bool, optional
        Overlaid as a green contour when the "show mask" checkbox is on.
    bad_tz : (T,Z) bool, optional
        Transient-bad-frame flags (see preprocess_tools.reliability); shown as red ticks under
        the frame slider so flagged/interpolated frames are easy to jump to and inspect.
    out_dir : str, optional
        Where "Save ROIs" / "Snapshot" write files (defaults to cwd).
    """

    def __init__(self, stages, fps=1.0, valid_mask=None, bad_tz=None, out_dir=None,
                 cmap='viridis', figsize=(15, 8)):
        if not stages:
            raise ValueError('stages must be a non-empty dict of name -> array')
        self.stages = stages
        self.fps = fps
        self.valid_mask = valid_mask
        self.bad_tz = bad_tz
        self.out_dir = out_dir or os.getcwd()
        self.cmap = cmap

        first = next(iter(stages.values()))
        self.Z = first.shape[1] if first.ndim == 4 else first.shape[0]
        self.H, self.W = first.shape[-2:]

        self.stage_name = next(iter(stages))
        self.z_mode = 'single'
        self.z_index = self.Z // 2
        self.frame = 0
        self.show_mask = False

        self.picks = []          # list of dict(name,color,kind,stage,z_mode,z_index,mask2d,trace)
        self._proj_cache = {}    # (stage_name, z_mode, z_index-or-None) -> projected array
        self._color_cycle = cycle(_PICK_COLORS)
        self._poly_selector = None

        self._build_figure(figsize)
        self._redraw_image(reset_clim=True)

    # -- data helpers --------------------------------------------------
    def _is_time_varying(self, name=None):
        return self.stages[name or self.stage_name].ndim == 4

    def _get_projected(self, name=None, z_mode=None, z_index=None):
        name = name or self.stage_name
        z_mode = z_mode or self.z_mode
        z_index = self.z_index if z_index is None else z_index
        key = (name, z_mode, z_index if z_mode == 'single' else None)
        if key not in self._proj_cache:
            self._proj_cache[key] = _project(self.stages[name], z_mode, z_index)
        return self._proj_cache[key]

    def _current_frame_image(self):
        proj = self._get_projected()
        return proj[self.frame] if self._is_time_varying() else proj

    def _mask_overlay(self):
        if self.valid_mask is None:
            return None
        return _project(self.valid_mask.astype(float), self.z_mode, self.z_index) > 0.5

    def _t_len(self):
        arr = self.stages[self.stage_name]
        return arr.shape[0] if arr.ndim == 4 else 1

    # -- figure construction --------------------------------------------
    def _build_figure(self, figsize):
        self.fig = plt.figure(figsize=figsize)
        self.ax_img = self.fig.add_axes([0.05, 0.38, 0.5, 0.58])
        self.ax_trace = self.fig.add_axes([0.60, 0.55, 0.37, 0.41])
        self.ax_ticks = self.fig.add_axes([0.05, 0.335, 0.5, 0.02])
        self.ax_ticks.set_xticks([]); self.ax_ticks.set_yticks([])

        img0 = self._current_frame_image()
        self.im = self.ax_img.imshow(img0, cmap=self.cmap, origin='upper')
        self.fig.colorbar(self.im, ax=self.ax_img, fraction=0.046, pad=0.04)
        self.mask_contour = None

        self.ax_trace.set_xlabel('time (s)'); self.ax_trace.set_ylabel('value')
        self.ax_trace.set_title('picked voxels / ROIs')

        # -- sliders / controls --
        ax_frame = self.fig.add_axes([0.05, 0.27, 0.42, 0.03])
        ax_play = self.fig.add_axes([0.005, 0.27, 0.04, 0.03])
        ax_z = self.fig.add_axes([0.05, 0.22, 0.42, 0.03])
        ax_vmin = self.fig.add_axes([0.05, 0.17, 0.42, 0.03])
        ax_vmax = self.fig.add_axes([0.05, 0.12, 0.42, 0.03])
        ax_reset = self.fig.add_axes([0.05, 0.02, 0.10, 0.04])
        ax_snap = self.fig.add_axes([0.17, 0.02, 0.10, 0.04])

        ax_stage = self.fig.add_axes([0.60, 0.28, 0.15, 0.20])
        ax_zmode = self.fig.add_axes([0.77, 0.28, 0.10, 0.20])
        ax_maskchk = self.fig.add_axes([0.89, 0.28, 0.09, 0.10])

        ax_draw = self.fig.add_axes([0.60, 0.16, 0.11, 0.05])
        ax_confirm = self.fig.add_axes([0.72, 0.16, 0.11, 0.05])
        ax_clear = self.fig.add_axes([0.84, 0.16, 0.11, 0.05])
        ax_ztheat = self.fig.add_axes([0.60, 0.09, 0.16, 0.05])
        ax_saverois = self.fig.add_axes([0.78, 0.09, 0.17, 0.05])
        ax_savepoints = self.fig.add_axes([0.60, 0.02, 0.17, 0.05])  # NEW
        ax_name = self.fig.add_axes([0.60, 0.055, 0.35, 0.03])  # ADJUSTED

        vmin0, vmax0 = np.nanpercentile(img0, [2, 98])
        self.slider_frame = Slider(ax_frame, 'Frame', 0, max(self._t_len() - 1, 0),
                                    valinit=0, valstep=1, valfmt='%d')
        self.slider_z = Slider(ax_z, 'Z', 0, self.Z - 1, valinit=self.z_index, valstep=1, valfmt='%d')
        self.slider_vmin = Slider(ax_vmin, 'vmin', float(np.nanmin(img0)), float(np.nanmax(img0)),
                                valinit=vmin0, color='coral')
        self.slider_vmax = Slider(ax_vmax, 'vmax', float(np.nanmin(img0)), float(np.nanmax(img0)),
                                valinit=vmax0, color='mediumseagreen')
        self.im.set_clim(vmin0, vmax0)

        self.btn_play = Button(ax_play, '>')
        self.btn_reset = Button(ax_reset, 'Reset limits')
        self.btn_snap = Button(ax_snap, 'Snapshot')
        self.radio_stage = RadioButtons(ax_stage, list(self.stages.keys()),
                                        active=list(self.stages.keys()).index(self.stage_name))
        self.radio_zmode = RadioButtons(ax_zmode, ['single', 'mean', 'max'], active=0)
        self.chk_mask = CheckButtons(ax_maskchk, ['show mask'], [False])
        self.btn_draw = Button(ax_draw, 'Draw ROI')
        self.btn_confirm = Button(ax_confirm, 'Confirm ROI')
        self.btn_clear = Button(ax_clear, 'Clear picks')
        self.btn_ztheat = Button(ax_ztheat, 'Z x time (last)')
        self.btn_saverois = Button(ax_saverois, 'Save ROIs to JSON')
        self.btn_savepoints = Button(ax_savepoints, 'Save points to JSON')  # NEW
        self.txt_name = TextBox(ax_name, 'next name', initial='')

        self.is_playing = False
        self.timer = self.fig.canvas.new_timer(interval=int(1000 / max(self.fps, 1)))
        self.timer.add_callback(self._advance_frame)

        self.slider_frame.on_changed(self._on_frame)
        self.slider_z.on_changed(self._on_z)
        self.slider_vmin.on_changed(self._on_clim)
        self.slider_vmax.on_changed(self._on_clim)
        self.btn_play.on_clicked(self._toggle_play)
        self.btn_reset.on_clicked(self._on_reset_clim)
        self.btn_snap.on_clicked(self._on_snapshot)
        self.radio_stage.on_clicked(self._on_stage)
        self.radio_zmode.on_clicked(self._on_zmode)
        self.chk_mask.on_clicked(self._on_mask_toggle)
        self.btn_draw.on_clicked(self._on_draw)
        self.btn_confirm.on_clicked(self._on_confirm_roi)
        self.btn_clear.on_clicked(self._on_clear)
        self.btn_ztheat.on_clicked(self._on_ztheat)
        self.btn_saverois.on_clicked(self._on_save_rois)
        self.btn_savepoints.on_clicked(self._on_save_points)  # NEW
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)

    def _title(self):
        tv = self._is_time_varying()
        t_str = f', t={self.frame}' if tv else ' (static)'
        z_str = f'Z={self.z_index}' if self.z_mode == 'single' else f'Z-{self.z_mode}'
        self.ax_img.set_title(f'{self.stage_name} | {z_str}{t_str}', fontsize=10)

    # -- redraw ----------------------------------------------------------
    def _redraw_image(self, reset_clim=False):
        img = self._current_frame_image()
        self.im.set_data(img)
        if reset_clim:
            vmin, vmax = np.nanpercentile(img, [2, 98])
            self.im.set_clim(vmin, vmax)
            self.slider_vmin.set_val(vmin)
            self.slider_vmax.set_val(vmax)
        self._draw_mask_overlay()
        self._draw_bad_frame_ticks()
        self._title()
        self.fig.canvas.draw_idle()

    def _draw_mask_overlay(self):
        if self.mask_contour is not None:
            self.mask_contour.remove()
            self.mask_contour = None
        if self.show_mask and self.valid_mask is not None:
            m = self._mask_overlay()
            self.mask_contour = self.ax_img.contour(m, colors='lime', linewidths=1)

    def _draw_bad_frame_ticks(self):
        self.ax_ticks.cla(); self.ax_ticks.set_xticks([]); self.ax_ticks.set_yticks([])
        if self.bad_tz is None or not self._is_time_varying() or self.bad_tz.shape[1] != self.Z:
            return
        flags = self.bad_tz[:, self.z_index] if self.z_mode == 'single' else self.bad_tz.any(axis=1)
        xs = np.where(flags)[0]
        if len(xs):
            self.ax_ticks.vlines(xs, 0, 1, color='red', linewidth=1)
        self.ax_ticks.set_xlim(0, max(self._t_len() - 1, 1))

    def _redraw_traces(self):
        self.ax_trace.cla()
        self.ax_trace.set_xlabel('time (s)'); self.ax_trace.set_ylabel('value')
        self.ax_trace.set_title('picked voxels / ROIs')
        for pick in self.picks:
            t = np.arange(len(pick['trace'])) / self.fps
            self.ax_trace.plot(t, pick['trace'], color=pick['color'],
                                label=f"{pick['name']} ({pick['stage']})", lw=1)
        # if self.picks:
        #     self.ax_trace.legend(fontsize=7, loc='upper right')
        self.fig.canvas.draw_idle()

    # -- callbacks ---------------------------------------------------------
    def _on_frame(self, val):
        self.frame = int(val)
        self._redraw_image()

    def _on_z(self, val):
        self.z_index = int(val)
        self._redraw_image()

    def _on_clim(self, val):
        self.im.set_clim(self.slider_vmin.val, self.slider_vmax.val)
        self.fig.canvas.draw_idle()

    def _on_reset_clim(self, event):
        self._redraw_image(reset_clim=True)

    def _on_stage(self, label):
        self.stage_name = label
        self.slider_frame.eventson = False
        self.slider_frame.valmax = max(self._t_len() - 1, 0)
        self.slider_frame.ax.set_xlim(0, max(self._t_len() - 1, 1))
        self.slider_frame.set_val(0)
        self.slider_frame.eventson = True
        self.frame = 0
        self._redraw_image(reset_clim=True)

    def _on_zmode(self, label):
        self.z_mode = label
        self._redraw_image(reset_clim=True)

    def _on_mask_toggle(self, label):
        self.show_mask = not self.show_mask
        self._draw_mask_overlay()
        self.fig.canvas.draw_idle()

    def _advance_frame(self):
        n = self._t_len()
        if n <= 1:
            return
        self.slider_frame.set_val((self.frame + 1) % n)

    def _toggle_play(self, event):
        if self.is_playing:
            self.timer.stop(); self.btn_play.label.set_text('>')
        else:
            self.timer.start(); self.btn_play.label.set_text('||')
        self.is_playing = not self.is_playing
        self.fig.canvas.draw_idle()

    def _on_snapshot(self, event):
        out = os.path.join(self.out_dir, 'manual_snapshots')
        os.makedirs(out, exist_ok=True)
        fname = f"snapshot_{self.stage_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        path = os.path.join(out, fname)
        self.fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f'Saved snapshot -> {path}')

    def _next_color(self):
        return next(self._color_cycle)

    def _next_name(self, kind):
        return self.txt_name.text.strip() or f'{kind}{len(self.picks) + 1}'

    def _trace_for_mask2d(self, mask2d):
        """Average trace over a boolean (H,W) mask, for the current stage/z_mode."""
        if not self._is_time_varying():
            return None
        proj = self._get_projected()
        return np.nanmean(proj[:, mask2d], axis=1)

    def _on_click(self, event):
        if event.inaxes is not self.ax_img or self._poly_selector is not None:
            return
        if event.xdata is None or event.ydata is None:
            return
        col, row = int(round(event.xdata)), int(round(event.ydata))
        if not (0 <= row < self.H and 0 <= col < self.W):
            return
        if not self._is_time_varying():
            val = self._current_frame_image()[row, col]
            print(f'{self.stage_name}[{row},{col}] = {val:.4g}')
            return
        mask2d = np.zeros((self.H, self.W), dtype=bool)
        mask2d[row, col] = True
        trace = self._trace_for_mask2d(mask2d)
        color = self._next_color()
        name = self._next_name('voxel')
        self.ax_img.plot(col, row, marker='x', color=color, ms=8, mew=2)
        self.picks.append(dict(name=name, color=color, kind='voxel', stage=self.stage_name,
                                z_mode=self.z_mode, z_index=self.z_index,
                                coords=(row, col), mask2d=mask2d, trace=trace))
        self.txt_name.set_val('')
        self._redraw_traces()
        self.fig.canvas.draw_idle()

    def _on_draw(self, event):
        if self._poly_selector is not None:
            self._poly_selector.disconnect_events()
        self._poly_selector = PolygonSelector(self.ax_img, onselect=lambda verts: None, useblit=True)

    def _on_confirm_roi(self, event):
        if self._poly_selector is None or len(self._poly_selector.verts) < 3:
            print('Draw a polygon (>=3 vertices, click Draw ROI first) before confirming.')
            return
        verts = list(self._poly_selector.verts)
        mask2d = _roi_mask_from_verts(verts, self.H, self.W)
        trace = self._trace_for_mask2d(mask2d)
        color = self._next_color()
        name = self._next_name('roi')
        patch_x, patch_y = zip(*(verts + [verts[0]]))
        self.ax_img.plot(patch_x, patch_y, color=color, lw=1.5)
        self.picks.append(dict(name=name, color=color, kind='roi', stage=self.stage_name,
                                z_mode=self.z_mode, z_index=self.z_index,
                                verts=verts, mask2d=mask2d, trace=trace))
        self._poly_selector.disconnect_events()
        self._poly_selector = None
        self.txt_name.set_val('')
        self._redraw_traces()
        self.fig.canvas.draw_idle()

    def _on_clear(self, event):
        self.picks = []
        if self._poly_selector is not None:
            self._poly_selector.disconnect_events()
            self._poly_selector = None
        for line in list(self.ax_img.lines):
            line.remove()
        self._redraw_traces()
        self.fig.canvas.draw_idle()

    def _on_ztheat(self, event):
        if not self.picks:
            print('No picks yet -- click a voxel or confirm an ROI first.')
            return
        pick = self.picks[-1]
        arr = self.stages[pick['stage']]
        if arr.ndim != 4:
            print(f"'{pick['stage']}' has no time axis -- pick a time-varying stage.")
            return
        mask2d = pick['mask2d']
        zt = np.nanmean(arr[:, :, mask2d], axis=2).T   # (Z, T)
        fig, ax = plt.subplots(figsize=(9, 3))
        t = np.arange(zt.shape[1]) / self.fps
        im = ax.imshow(zt, aspect='auto', cmap=self.cmap, extent=[t[0], t[-1], self.Z, 0])
        ax.set_xlabel('time (s)'); ax.set_ylabel('Z slice')
        ax.set_title(f"{pick['stage']}: '{pick['name']}' across all Z")
        fig.colorbar(im, ax=ax, label='value', fraction=0.03)
        plt.tight_layout()
        plt.show()

    def _on_save_rois(self, event):
        rois = {p['name']: [[float(x), float(y)] for x, y in p['verts']]
                for p in self.picks if p['kind'] == 'roi'}
        if not rois:
            print('No ROIs to save (only voxel picks so far).')
            return
        out = os.path.join(self.out_dir, 'qc')
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, 'manual_rois.json')
        if os.path.exists(path):
            with open(path) as f:
                existing = json.load(f)
            existing.update(rois)
            rois = existing
        with open(path, 'w') as f:
            json.dump(rois, f, indent=2)
        print(f'Saved {len(rois)} ROI(s) -> {path}')

    def _on_save_points(self, event):
        """Save voxel picks with their traces to JSON file."""
        if not any(p['kind'] == 'voxel' for p in self.picks):
            print('No voxel points to save (only ROIs so far).')
            return
        
        # Build points dictionary with coordinates and traces
        points = {}
        for p in self.picks:
            if p['kind'] == 'voxel':
                trace_data = p['trace'].tolist() if p['trace'] is not None else []
                points[p['name']] = {
                    'coords': [int(p['coords'][0]), int(p['coords'][1])],
                    'trace': trace_data,
                    'stage': p['stage'],
                    'z_mode': p['z_mode'],
                    'z_index': int(p['z_index'])
                }
        
        out = os.path.join(self.out_dir, 'qc')
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, 'manual_points.json')
        
        if os.path.exists(path):
            with open(path) as f:
                existing = json.load(f)
            existing.update(points)
            points = existing
        
        with open(path, 'w') as f:
            json.dump(points, f, indent=2)
        print(f'Saved {len(points)} point(s) with traces -> {path}')


def launch_explorer(proc, out_dir=None, cmap='viridis'):
    """Build the stages dict from a ReliableProcessedRecording and launch a VolumeExplorer at
    the pipeline's final (binned) resolution. Run `%matplotlib widget` first."""
    stages = {'dRR0_filtered': proc.dRR0_filtered, 'dRR0': proc.dRR0, 'ratio': proc.ratio,
              'valid_mask': proc.valid_mask.astype(float)}
    if proc.valid_mask_pre_snr is not None:
        stages['valid_mask_pre_snr'] = proc.valid_mask_pre_snr.astype(float)
    for key in ('rfp_ref', 'snr_map', 'reliability_map'):
        val = getattr(proc, key, None)
        if val is not None:
            stages[key] = val
    return VolumeExplorer(stages, fps=proc.cfg.fps, valid_mask=proc.valid_mask,
                           bad_tz=proc.bad_tz, out_dir=out_dir, cmap=cmap)


def launch_raw_explorer(raw, fps=1.0, out_dir=None, cmap='viridis'):
    """Explore the RAW (pre-mask, native-resolution) gfp/rfp volumes (e.g. from
    preprocess_steps.step1.load_data). Kept separate from launch_explorer since spatial binning
    means raw and final-processed stages don't share the same (H,W) grid."""
    stages = {'gfp_raw': raw.gfp, 'rfp_raw': raw.rfp}
    return VolumeExplorer(stages, fps=fps, out_dir=out_dir, cmap=cmap)
