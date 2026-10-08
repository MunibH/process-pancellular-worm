"""Interactive validation of g5ht_preproc outputs (used by ``preprocess_validation.ipynb``).

Everything is loaded lazily from ``<OUT_DIR>/preprocess[_<tag>]/{extract,preprocessed}.zarr`` and the
registered source zarr. The 4-D arrays are chunked (T, 1, H, W), so one z-plane of one array is a single
52 MB chunk: the viewers work plane by plane and cache planes (LRU), which makes frame scrubbing instant after
the first read of a plane. The h-/w-/z-projections need every plane once; they are computed in one streaming
pass per signal and cached in ``preprocess[_tag]/qc/validation_cache/``. Needs ``%matplotlib widget`` (ipympl)
for the scrubbers; the time-series views use plotly (hover, zoom).

    S = Session('/orcd/data/.../worm001.nd2')          # or Session(nd2, tag='elastix')
    frame_scrubber(S)                                  # plane / z-, h-, w-MIP scrubber + behaviour, click a voxel
    behavior_view(S)                                   # behaviour stacked over the global dR/R0
    rfp_profile_tool(S)                                # RFP anatomy scrubber with drawn intensity profiles
    kymograph_view(S); mask_view(S); frames_view(S); roi_view(S); rfp_modes_view(S)
    gfp_only_test(S, z=20)                             # is the non-ratiometric signal cleaner?
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from collections import OrderedDict
from typing import Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from g5ht_preproc import io  # noqa: E402
from g5ht_preproc.params import BAD_SAMPLE, EXCL, FRAME_BAD  # noqa: E402
from g5ht_preproc.temporal import highpass, nan_corr  # noqa: E402

PLANE_ARRAYS_PP = ('ratio', 'dRR0', 'dRR0_filtered', 'bad_sample', 'filled')
PLANE_ARRAYS_EX = ('gfp', 'rfp')
PIX_UM = 0.36          # native xy pixel (µm)
Z_UM = 1.08            # z step (µm)

# signals of the scrubber: kind -> label. 'ratio', 'dRR0', 'dRR0_filtered' are NaN outside the valid mask in the
# store, so 'mask off' only reveals more for the extract-based kinds (gfp, rfp, plain_ratio).
KIND_LABELS = OrderedDict([('gfp', 'G/Gref−1'), ('rfp', 'R/Rref−1'), ('plain_ratio', 'G/R plain'),
                           ('ratio', 'Q/R0−1'), ('dRR0_filtered', 'dRR0_filtered')])
KIND_COLORS = {'gfp': 'tab:green', 'rfp': 'tab:red', 'plain_ratio': 'tab:orange', 'ratio': 'tab:gray',
               'dRR0_filtered': 'k', 'rfp_raw': 'tab:red'}
VIEW_PANELS = OrderedDict([('z-plane', ('plane',)), ('z-MIP', ('z',)), ('h-MIP', ('h',)), ('w-MIP', ('w',)),
                           ('all three', ('z', 'w', 'h'))])
PANEL_TITLES = {'plane': 'plane', 'z': 'z-MIP', 'h': 'h-MIP (rows = z)', 'w': 'w-MIP (cols = z)'}


# ----------------------------------------------------------------------------- data access
class Session:
    """One preprocessed recording: lazy zarr handles, per-plane LRU cache, projections, behaviour traces, ROIs."""

    def __init__(self, nd2_or_dir: str, tag: Optional[str] = None, raw: bool = True, disk_cache: bool = True,
                 max_planes: int = 32):
        if tag is not None:
            if tag:
                os.environ['G5HT_TAG'] = tag
            else:
                os.environ.pop('G5HT_TAG', None)
        self.tag = os.environ.get('G5HT_TAG', '')
        self.out_dir = io.out_dir_from(nd2_or_dir)
        self.pre_dir = io.preprocess_dir(self.out_dir)          # fixed now: G5HT_TAG may change for another Session
        self.cache_dir = os.path.join(self.pre_dir, 'qc', 'validation_cache') if disk_cache else None
        self.pp = io.load_preprocessed(self.out_dir)
        self.E = io.load_extract(self.out_dir)
        self.meta = self.pp.meta
        self.params = self.meta.get('params', {})
        self.T, self.Z, self.H, self.W = self.pp.shape
        self.fps = self.pp.fps
        self.t_s = np.asarray(self.pp.t_s, float)
        self.enc = self.pp.encounter_frame
        self.bin_hw = int(self.params.get('bin_hw', 3))
        self.um = (Z_UM, PIX_UM * self.bin_hw, PIX_UM * self.bin_hw)   # binned (z, y, x) voxel size
        self.valid = np.asarray(self.pp.valid_mask, bool)
        self.frame_ok = np.asarray(self.pp.frame_ok, bool)
        self.raw = None
        if raw:
            rp = os.path.join(self.out_dir, f"{self.params.get('reg_type', 'registered_finetuned')}.zarr")
            if os.path.exists(rp):
                import zarr
                self.raw = zarr.open(rp, mode='r')
        self.max_planes = int(max_planes)
        self._planes = OrderedDict()
        self._proj = {}
        self._rois = None
        self._traces = None
        self._rev = None
        self.rev_source = None
        print(f"{os.path.basename(self.out_dir)}  tag={self.tag or '(none)'}  correction={self.params.get('correction')}  "
              f"T={self.T} Z={self.Z} H={self.H} W={self.W}  fps={self.fps:.3f}  encounter frame={self.enc}  "
              f"valid voxels={int(self.valid.sum())}  bad frames={int((~self.frame_ok).sum())}")

    # -- planes (LRU cache: one chunk read per (array, z)) --
    def plane(self, name: str, z: int, cache: bool = True) -> np.ndarray:
        key = (name, int(z))
        if key in self._planes:
            self._planes.move_to_end(key)
            return self._planes[key]
        arr = self.E.array(name) if name in PLANE_ARRAYS_EX else self.pp.array(name)
        x = np.asarray(arr[:, int(z)])
        if cache:
            self._planes[key] = x
            while len(self._planes) > self.max_planes:
                self._planes.popitem(last=False)
        return x

    def ref(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self.pp, name), float)

    def _rel(self, kind: str, z: int, cache: bool = True, yx=None) -> np.ndarray:
        """Unmasked relative signal of one plane, (T, H, W), or of one voxel column, (T,), if ``yx`` is given."""
        def P(name):
            a = self.plane(name, z, cache)
            return a if yx is None else a[:, yx[0], yx[1]]

        def R(a):
            r = np.asarray(a, float)[z]
            return r[None] if yx is None else r[yx[0], yx[1]]

        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if kind == 'gfp':
                x = P('gfp') / R(self.ref('gfp_ref')) - 1.0
            elif kind == 'rfp':
                x = P('rfp') / R(self.ref('rfp_ref')) - 1.0
            elif kind == 'rfp_raw':
                x = P('rfp')
            elif kind == 'plain_ratio':
                q = P('gfp') / P('rfp')
                q = np.where(np.isfinite(q), q, np.nan)
                x = q / np.nanmedian(q[self.frame_ok], axis=0) - 1.0
            elif kind == 'ratio':
                x = P('ratio') / R(self.pp.R0_primary) - 1.0
            else:
                x = P(kind)
        return np.asarray(x, np.float32)

    def rel_plane(self, kind: str, z: int, masked: bool = True) -> np.ndarray:
        """(T, H, W) view of one plane: 'gfp' = G/Gref−1, 'rfp' = R/Rref−1, 'plain_ratio' = (G/R)/median_t(G/R)−1,
        'ratio' = Q/R0−1 (the stored corrected ratio over the primary baseline), 'dRR0' / 'dRR0_filtered' as
        stored, 'rfp_raw' = binned RFP intensity. ``masked`` sets invalid voxels to NaN (the stored ratio family is
        NaN there anyway)."""
        x = self._rel(kind, z)
        return np.where(self.valid[z][None], x, np.nan).astype(np.float32) if masked else x

    def raw_frame(self, t: int, z: int) -> Optional[np.ndarray]:
        """(2, H_native, W_native) uint16 from the registered source zarr (one chunk)."""
        if self.raw is None:
            return None
        return np.asarray(self.raw[int(t), :, int(z)])

    # -- projections (one streaming pass over the planes, cached in memory and on disk) --
    def _stamp(self) -> str:
        m = ['v2']                                                  # bump when the cached content changes
        for name in ('preprocessed.zarr', 'extract.zarr'):
            p = os.path.join(self.pre_dir, name, 'zarr.json')
            m.append(f'{os.path.getmtime(p):.0f}' if os.path.exists(p) else '0')
        return '_'.join(m)

    def projections(self, kind: str, progress=None) -> dict:
        """Max and mean projections of the relative signal ``kind`` along each axis, with and without the valid
        mask: ``P[(stat, masked, axis)]``, stat 'max' | 'mean', axis 'z' -> (T, H, W), 'h' -> (T, Z, W),
        'w' -> (T, Z, H); ``P[('argmax', masked, 'z')]`` is the plane each z-max came from (int8, −1 = none). Planes are streamed (not put in the plane cache). The result is kept in memory and, with
        ``disk_cache``, in ``qc/validation_cache/proj_<kind>.npz``, recomputed when the zarr stores change.
        ``progress(z, Z)`` is called per plane."""
        if kind in self._proj:
            return self._proj[kind]
        stamp = self._stamp()
        path = os.path.join(self.cache_dir, f'proj_{kind}.npz') if self.cache_dir else None
        if path and os.path.exists(path):
            try:
                with np.load(path) as f:
                    if str(f['stamp']) == stamp:
                        P = {}
                        for k in f.files:
                            if k != 'stamp':
                                s, m, a = k.split('_')
                                P[(s, m == 'm', a)] = f[k] if s == 'argmax' else f[k].astype(np.float32)
                        self._proj[kind] = P
                        return P
            except Exception as e:  # noqa: BLE001
                print(f'[projections] ignoring unreadable cache {path}: {e}')
        T, Z, H, W = self.T, self.Z, self.H, self.W
        P = {}
        for s in ('max', 'mean'):
            for m in (True, False):
                P[(s, m, 'h')] = np.full((T, Z, W), np.nan, np.float32)
                P[(s, m, 'w')] = np.full((T, Z, H), np.nan, np.float32)
        zmax = {m: np.full((T, H, W), np.nan, np.float32) for m in (True, False)}
        zsum = {m: np.zeros((T, H, W), np.float32) for m in (True, False)}
        zn = {m: np.zeros((T, H, W), np.int16) for m in (True, False)}
        zarg = {m: np.full((T, H, W), -1, np.int8) for m in (True, False)}
        for z in range(Z):
            if progress is not None:
                progress(z, Z)
            x = self._rel(kind, z, cache=False)
            for m in (True, False):
                xm = np.where(self.valid[z][None], x, np.nan) if m else x
                with np.errstate(all='ignore'), warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    P[('max', m, 'h')][:, z] = np.nanmax(xm, axis=1)
                    P[('mean', m, 'h')][:, z] = np.nanmean(xm, axis=1)
                    P[('max', m, 'w')][:, z] = np.nanmax(xm, axis=2)
                    P[('mean', m, 'w')][:, z] = np.nanmean(xm, axis=2)
                with np.errstate(invalid='ignore'):
                    zarg[m][(xm > zmax[m]) | (np.isnan(zmax[m]) & np.isfinite(xm))] = z
                np.fmax(zmax[m], xm, out=zmax[m])
                f = np.isfinite(xm)
                zsum[m] += np.where(f, xm, 0)
                zn[m] += f
        for m in (True, False):
            P[('max', m, 'z')] = zmax[m]
            P[('argmax', m, 'z')] = zarg[m]
            with np.errstate(all='ignore'):
                P[('mean', m, 'z')] = np.where(zn[m] > 0, zsum[m] / np.maximum(zn[m], 1), np.nan).astype(np.float32)
        self._proj[kind] = P
        if path:
            def small(s, v):                         # float16 on disk (clipped: G/R explodes where R ~ 0)
                if s == 'argmax' or kind == 'rfp_raw':
                    return v
                return np.clip(v, -6e4, 6e4).astype(np.float16)
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                np.savez_compressed(path, stamp=np.array(stamp),
                                    **{f"{s}_{'m' if m else 'a'}_{a}": small(s, v) for (s, m, a), v in P.items()})
            except OSError as e:
                print(f'[projections] could not write cache {path}: {e}')
        return P

    # -- behaviour --
    def reversals(self) -> np.ndarray:
        """Per-volume reversal fraction (NIR ``reversal_mask`` aggregated to the confocal clock); falls back to
        ``velocity < 0`` when the NIR files are missing. ``rev_source`` says which."""
        if self._rev is None:
            rev = None
            try:
                from g5ht_preproc.context import load_behavior_safe
                b = load_behavior_safe(self.out_dir, verbose=False)
                if b is not None and getattr(b, 'reversals_confocal', None) is not None:
                    r = np.asarray(b.reversals_confocal, float).ravel()[:self.T]
                    rev = np.concatenate([r, np.full(self.T - r.size, np.nan)])
                    self.rev_source = 'NIR reversal_mask'
            except Exception as e:  # noqa: BLE001
                print(f'[reversals] NIR behaviour unavailable ({type(e).__name__}: {e})')
            if rev is None and self.pp.has('beh_velocity'):
                v = np.asarray(self.pp.beh_velocity, float)[:self.T]
                rev = np.where(np.isfinite(v), (v < 0).astype(float), np.nan)
                self.rev_source = 'velocity < 0'
            if rev is None:
                rev = np.full(self.T, np.nan)
                self.rev_source = 'none'
            self._rev = rev
        return self._rev

    # -- per-frame traces --
    def traces(self) -> pd.DataFrame:
        if self._traces is not None:
            return self._traces.copy()
        pp = self.pp
        d = {'t_s': self.t_s, 'frame_ok': self.frame_ok}
        for k in ('beh_speed', 'beh_pumping', 'beh_velocity', 'beh_posture_head_curv', 'beh_posture_body_curv',
                  'beh_posture_angvel', 'zncc_patch_mean_t', 'global_gfp', 'global_rfp', 'global_signal',
                  'invalid_frac_t', 'null_region_t', 'bad_sample_frac_t', 'missing_frac_t'):
            if pp.has(k):
                d[k.replace('beh_', '')] = np.asarray(getattr(pp, k), float)[:self.T]
        if pp.has('beh_posture_pc'):
            pc = np.asarray(pp.beh_posture_pc, float)
            for i in range(min(2, pc.shape[1])):
                d[f'posture_pc{i + 1}'] = pc[:self.T, i]
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if pp.has('beh_posture_angles'):                       # (T, 100) radians, head -> tail
                a = np.asarray(pp.beh_posture_angles, float)[:self.T]
                d['mean_abs_angle'] = np.nanmean(np.abs(a), axis=1)
                d['head_angle'] = np.nanmean(a[:, :10], axis=1)
            if pp.has('kymo_ap_t'):
                d['population_dRR0'] = np.nanmean(np.asarray(pp.kymo_ap_t, float), axis=1)
            if pp.has('zmip'):                                     # the old notebook's mip_1d (z-max biases upward)
                d['global_zmip'] = np.nanmean(np.asarray(pp.zmip, float), axis=(1, 2))
            if pp.has('zncc_tz'):
                d['zncc_plane_mean'] = np.nanmean(np.asarray(pp.zncc_tz, float), axis=1)
        d['reversal'] = self.reversals()
        self._traces = pd.DataFrame(d)
        return self._traces.copy()

    def voxel_traces(self, z: int, y: int, x: int, masked: bool = True) -> pd.DataFrame:
        d = {'t_s': self.t_s}
        keep = bool(self.valid[z, y, x]) or not masked
        for kind, col in list(KIND_LABELS.items()) + [('dRR0', 'dRR0')]:
            v = self._rel(kind, z, yx=(y, x))
            d[col] = v if keep else np.full_like(v, np.nan)
        bs = self.plane('bad_sample', z)[:, y, x].astype(int)
        for name, bit in BAD_SAMPLE.items():
            d[f'flag_{name}'] = (bs & bit) > 0
        d['filled'] = self.plane('filled', z)[:, y, x].astype(bool)
        return pd.DataFrame(d)

    # -- ROIs --
    @property
    def rois(self) -> dict:
        if self._rois is None:
            from g5ht_preproc.access import roi_masks
            m, _, _ = roi_masks(self.out_dir, (self.Z, self.H, self.W), self.bin_hw)
            self._rois = dict(m)
            if self.pp.has('null_mask'):
                self._rois['null_region'] = np.asarray(self.pp.null_mask, bool)
        return self._rois

    def roi_traces(self, signal: str = 'dRR0_filtered') -> pd.DataFrame:
        from g5ht_preproc.access import roi_traces
        return roi_traces(self.pp, self.rois, signal=signal)

    def exclusion_table(self) -> pd.DataFrame:
        er = np.asarray(self.pp.exclude_reason).astype(int)
        tissue = (er & EXCL['outside_tissue']) == 0
        rows = [{'reason': k, 'bit': int(np.log2(b)), 'n_voxels': int(((er & b) > 0).sum()),
                 'pct_of_tissue': 100 * float(((er & b) > 0)[tissue].mean())} for k, b in EXCL.items()]
        rows.append({'reason': 'VALID', 'bit': -1, 'n_voxels': int(self.valid.sum()),
                     'pct_of_tissue': 100 * float(self.valid[tissue].mean())})
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- helpers
def _pct_limits(x, lo=1, hi=99, sym=False):
    with np.errstate(all='ignore'):
        f = x[np.isfinite(x)]
    if f.size == 0:
        return (-1, 1) if sym else (0, 1)
    a, b = np.percentile(f, [lo, hi])
    if sym:
        m = max(abs(a), abs(b))
        return -m, m
    return a, b


def _vline(ax, x, **kw):
    return ax.axvline(x, color='k', lw=0.8, alpha=0.6, **kw)


def _mark_encounter(ax, S):
    if S.enc is not None:
        ax.axvline(S.t_s[S.enc], color='red', lw=0.8, ls='--', alpha=0.7)


def _shade_bad(ax, S, t=None):
    t = S.t_s if t is None else t
    ax.fill_between(t, 0, 1, where=~S.frame_ok, transform=ax.get_xaxis_transform(), color='k', alpha=0.08, lw=0)


def _toolbar_busy(fig) -> bool:
    """True while the zoom / pan tool is active (clicks then belong to the toolbar)."""
    tb = getattr(fig.canvas, 'toolbar', None)
    return bool(str(getattr(tb, 'mode', '') or ''))


def _quiet_canvas(*figs):
    for f in figs:
        try:
            f.canvas.header_visible = False
            f.canvas.toolbar_position = 'bottom'
        except Exception:  # noqa: BLE001  (non-widget backend)
            pass


class _FrameControls:
    """Play / slider / ±1 / ±10 / frame box / go-to-encounter, plus arrow keys (shift = ±10) on a canvas."""

    def __init__(self, T: int, t0: int, enc: Optional[int] = None):
        import ipywidgets as W
        self.T = int(T)
        self.slider = W.IntSlider(int(t0), 0, self.T - 1, description='frame', layout=W.Layout(width='98%'))
        self.play = W.Play(value=int(t0), min=0, max=self.T - 1, step=1, interval=200)
        W.jslink((self.play, 'value'), (self.slider, 'value'))
        self.text = W.BoundedIntText(int(t0), min=0, max=self.T - 1, layout=W.Layout(width='80px'))
        W.jslink((self.text, 'value'), (self.slider, 'value'))
        self.interval = W.BoundedIntText(200, min=20, max=5000, description='ms/frame',
                                         layout=W.Layout(width='150px'))
        W.jslink((self.interval, 'value'), (self.play, 'interval'))
        self.buttons = []
        for lab, d in (('◀◀ −10', -10), ('◀ −1', -1), ('+1 ▶', 1), ('+10 ▶▶', 10)):
            b = W.Button(description=lab, layout=W.Layout(width='72px'))
            b.on_click(lambda _, d=d: self.step(d))
            self.buttons.append(b)
        self.enc_btn = W.Button(description='→ encounter', layout=W.Layout(width='100px'), disabled=enc is None)
        self.enc_btn.on_click(lambda _: setattr(self.slider, 'value', int(enc)))

    @property
    def value(self) -> int:
        return int(self.slider.value)

    @value.setter
    def value(self, t):
        self.slider.value = int(np.clip(t, 0, self.T - 1))

    def step(self, d: int):
        self.value = self.value + d

    def observe(self, fn):
        self.slider.observe(fn, 'value')

    def on_key(self, event):
        k = event.key or ''
        if k in ('left', 'right', 'shift+left', 'shift+right'):
            self.step((10 if k.startswith('shift') else 1) * (1 if k.endswith('right') else -1))

    def set_disabled(self, flag: bool):
        for w in [self.slider, self.play, self.text, self.enc_btn] + self.buttons:
            w.disabled = flag

    def box(self):
        import ipywidgets as W
        b = self.buttons
        return W.VBox([W.HBox([self.play, self.interval, b[0], b[1], self.text, b[2], b[3], self.enc_btn]),
                       self.slider])


# ----------------------------------------------------------------------------- frame scrubber
class FrameScrubber:
    """Scrub through frames of one z-plane or of the z-, h- and w-projections (each alone or all three as
    orthogonal views) for any of G/Gref−1, R/Rref−1, plain G/R, Q/R0−1 and dRR0_filtered, with one shared
    colour bar (lo / hi), a valid-mask toggle, bad-sample overlay, and speed / pumping / ZNCC / posture in
    separate rows underneath. A click sets a 3-D cursor: the plane and the z-MIP set (y, x), the h-MIP (z, x),
    the w-MIP (z, y); a z-MIP click takes z from the plane the max came from at this frame (for the mean
    projection: the brightest valid voxel of that column in the RFP reference).
    The signal row shows the projected-pixel trace of the clicked view and the voxel trace at the cursor.
    Click a trace row to jump to that time; left / right arrow keys on a figure step frames (shift = 10)."""

    def __init__(self, S: Session, z: Optional[int] = None, kinds=('gfp', 'rfp', 'ratio', 'dRR0_filtered'),
                 view: str = 'z-plane', show_raw: bool = False, lim: float = 0.5):
        import ipywidgets as W
        import matplotlib.pyplot as plt
        self.S = S
        self.tr = S.traces()
        self.z = int(z if z is not None else S.Z // 2)
        self.cursor = None                 # (z, y, x)
        self.click = None                  # (panel view, row, col) of the last image click
        self.planes, self.planes_key, self.bad = {}, None, None
        self.panels, self.cbar, self.norm = [], None, None
        self._busy = False

        self.fc = _FrameControls(S.T, S.enc or 0, S.enc)
        self.view_tb = W.ToggleButtons(options=list(VIEW_PANELS), value=view, description='view',
                                       style={'button_width': '80px'})
        self.stat_tb = W.ToggleButtons(options=['max', 'mean'], value='max', description='projection',
                                       tooltips=['max projection (biased upward on noisy signed data)',
                                                 'mean over the projected axis'], style={'button_width': '55px'})
        self.kind_tb = OrderedDict((k, W.ToggleButton(value=k in kinds, description=lab, layout=W.Layout(width='120px')))
                                   for k, lab in KIND_LABELS.items())
        self.z_sl = W.IntSlider(self.z, 0, S.Z - 1, description='z', continuous_update=False)
        self.lo = W.FloatText(-lim, description='lo', layout=W.Layout(width='150px'))
        self.hi = W.FloatText(lim, description='hi', layout=W.Layout(width='150px'))
        self.auto_btn = W.Button(description='auto lo/hi', layout=W.Layout(width='90px'),
                                 tooltip='1–99th percentile of the images on screen')
        self.sym_cb = W.Checkbox(True, description='symmetric', indent=False, layout=W.Layout(width='95px'))
        self.cmap_dd = W.Dropdown(options=['RdBu_r', 'magma', 'viridis', 'gray'], value='RdBu_r',
                                  layout=W.Layout(width='100px'))
        self.mask_tb = W.ToggleButton(True, description='mask on', tooltip='blank invalid voxels + valid contour',
                                      layout=W.Layout(width='90px'))
        self.flag_cb = W.Checkbox(True, description='bad-sample overlay (plane)', indent=False)
        self.raw_cb = W.Checkbox(bool(show_raw and S.raw is not None), description='native raw (plane)',
                                 indent=False, disabled=S.raw is None)
        self.info = W.HTML()

        with plt.ioff():
            self.fig = plt.figure(figsize=(15, 4))
            self.tfig, self.tax = plt.subplots(5, 1, figsize=(15, 8), sharex=True,
                                               gridspec_kw={'height_ratios': [2.2, 1, 1, 1, 1], 'hspace': 0.12})
            self.rfig, self.rax = plt.subplots(1, 2, figsize=(15, 3))
        _quiet_canvas(self.fig, self.tfig, self.rfig)
        self.raw_ims = [None, None]
        for ax in self.rax:
            ax.set_axis_off()
        self.fig.canvas.mpl_connect('button_press_event', self.on_img_click)
        self.tfig.canvas.mpl_connect('button_press_event', self.on_trace_click)
        for f in (self.fig, self.tfig):
            f.canvas.mpl_connect('key_press_event', self.fc.on_key)

        self.rebuild()
        self.draw_traces()
        self.draw_signal()
        self.update()

        self.fc.observe(lambda _: self.update())
        self.z_sl.observe(self.on_z, 'value')
        self.view_tb.observe(self.on_layout, 'value')
        for tb in self.kind_tb.values():
            tb.observe(self.on_layout, 'value')
        self.stat_tb.observe(self.on_content, 'value')
        self.mask_tb.observe(self.on_mask, 'value')
        self.lo.observe(self.on_lim, 'value')
        self.hi.observe(self.on_lim, 'value')
        self.auto_btn.on_click(lambda _: self.auto_limits())
        self.cmap_dd.observe(self.on_cmap, 'value')
        self.flag_cb.observe(lambda _: self.update(), 'value')
        self.raw_cb.observe(self.on_raw, 'value')

    # -- state helpers --
    @property
    def t(self) -> int:
        return self.fc.value

    @property
    def views(self):
        return VIEW_PANELS[self.view_tb.value]

    def kinds(self):
        k = [k for k, tb in self.kind_tb.items() if tb.value]
        return k or ['dRR0_filtered']

    def _msg(self, s):
        self.info.value = f'<i>{s}</i>'

    def ensure_data(self):
        S, kinds = self.S, self.kinds()
        if 'plane' in self.views:
            for k in kinds:
                if self.planes_key != self.z or k not in self.planes:
                    if self.planes_key != self.z:
                        self.planes = {}
                    self._msg(f'reading plane z={self.z}: {KIND_LABELS[k]} …')
                    self.planes[k] = S._rel(k, self.z)
                    self.planes_key = self.z
            self.bad = S.plane('bad_sample', self.z)
        else:
            for k in kinds:
                if k not in S._proj:
                    S.projections(k, progress=lambda z, Z, k=k: self._msg(
                        f'projections of {KIND_LABELS[k]}: plane {z + 1}/{Z} (first time only, then cached) …'))

    def valid2d(self, v):
        V = self.S.valid
        return {'plane': V[self.z], 'z': V.any(0), 'h': V.any(1), 'w': V.any(2).T}[v]

    def frame_image(self, kind, v, t):
        m = self.mask_tb.value
        if v == 'plane':
            x = self.planes[kind][t]
            return np.where(self.S.valid[self.z], x, np.nan) if m else x
        img = self.S.projections(kind)[(self.stat_tb.value, m, v)][t]
        return img.T if v == 'w' else img

    # -- layout --
    def rebuild(self):
        from matplotlib.colors import Normalize
        S = self.S
        self.ensure_data()
        kinds, views = self.kinds(), self.views
        fig = self.fig
        fig.clf()
        self.panels = []
        self.norm = Normalize(self.lo.value, self.hi.value)
        H, W, Z = S.H, S.W, S.Z
        n = len(kinds)
        shape = {'plane': (H, W), 'z': (H, W), 'h': (Z, W), 'w': (H, Z)}
        if len(views) == 3:
            cbw = 0.03 * n * (W + Z)
            gs = fig.add_gridspec(2, 2 * n + 1, width_ratios=[W, Z] * n + [cbw], height_ratios=[H, Z],
                                  wspace=0.03, hspace=0.04, left=0.01, right=0.95, top=0.9, bottom=0.02)
            for i, k in enumerate(kinds):
                az = fig.add_subplot(gs[0, 2 * i])
                aw = fig.add_subplot(gs[0, 2 * i + 1], sharey=az)
                ah = fig.add_subplot(gs[1, 2 * i], sharex=az)
                for ax, v in ((az, 'z'), (aw, 'w'), (ah, 'h')):
                    self._add_panel(ax, k, v, title=(KIND_LABELS[k] + '  (z-MIP | w-MIP, h-MIP below)') if v == 'z' else None)
            cax = fig.add_subplot(gs[0, -1])
            wu, hu = n * (W + Z) + cbw, H + Z
        else:
            v = views[0]
            h, w = shape[v]
            cbw = 0.04 * n * w
            gs = fig.add_gridspec(1, n + 1, width_ratios=[w] * n + [cbw], wspace=0.04,
                                  left=0.01, right=0.95, top=0.86, bottom=0.03)
            for i, k in enumerate(kinds):
                self._add_panel(fig.add_subplot(gs[0, i]), k, v, title=f'{KIND_LABELS[k]}  ({PANEL_TITLES[v]})')
            cax = fig.add_subplot(gs[0, -1])
            wu, hu = n * w + cbw, h
        self.cbar = fig.colorbar(self.panels[0]['im'], cax=cax)
        self.cbar.ax.tick_params(labelsize=7)
        height = float(np.clip(15 * 0.94 * hu / wu / (0.88 if len(views) == 3 else 0.83), 2.2, 9))
        fig.set_size_inches(15, height, forward=True)
        self.draw_contours()

    def _add_panel(self, ax, kind, v, title=None):
        im = ax.imshow(self.frame_image(kind, v, self.t), cmap=self.cmap_dd.value, norm=self.norm,
                       interpolation='nearest', aspect='equal')
        ax.set_xticks([]); ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=8)
        ovl = None
        if v == 'plane':
            ovl = ax.imshow(np.zeros(im.get_array().shape + (4,), np.float32), interpolation='nearest')
        cross = [ax.axhline(0, color='cyan', lw=0.6, visible=False), ax.axvline(0, color='cyan', lw=0.6, visible=False)]
        self.panels.append({'ax': ax, 'im': im, 'kind': kind, 'view': v, 'ovl': ovl, 'contour': None, 'cross': cross})

    def draw_contours(self):
        for p in self.panels:
            if p['contour'] is not None:
                p['contour'].remove()
                p['contour'] = None
            if self.mask_tb.value:
                p['contour'] = p['ax'].contour(self.valid2d(p['view']), levels=[0.5], colors='lime', linewidths=0.4)

    # -- per-frame update --
    def update(self):
        S, t = self.S, self.t
        for p in self.panels:
            p['im'].set_data(self.frame_image(p['kind'], p['view'], t))
            if p['ovl'] is not None:
                rgba = np.zeros((S.H, S.W, 4), np.float32)
                if self.flag_cb.value and self.bad is not None:
                    b = self.bad[t]
                    rgba[..., 0] = 1.0
                    rgba[..., 3] = np.where(b > 0, 0.55, 0.0)
                    rgba[(b & BAD_SAMPLE['patch']) > 0, 1] = 0.6                     # patch flag: orange
                p['ovl'].set_data(rgba)
        self.draw_cross()
        self.update_raw()
        for c in self.tcur:
            c.set_xdata([S.t_s[t], S.t_s[t]])
        self.update_info()
        self.fig.canvas.draw_idle()
        self.tfig.canvas.draw_idle()

    def draw_cross(self):
        for p in self.panels:
            hl, vl = p['cross']
            if self.cursor is None:
                hl.set_visible(False); vl.set_visible(False)
                continue
            z, y, x = self.cursor
            r, c = {'plane': (y, x), 'z': (y, x), 'h': (z, x), 'w': (y, z)}[p['view']]
            hl.set_ydata([r, r]); vl.set_xdata([c, c])
            hl.set_visible(True); vl.set_visible(True)

    def update_raw(self):
        S = self.S
        show = self.raw_cb.value and S.raw is not None and 'plane' in self.views
        if not show:
            if any(im is not None for im in self.raw_ims):
                for ax in self.rax:
                    ax.clear(); ax.set_axis_off()
                self.raw_ims = [None, None]
                self.rfig.canvas.draw_idle()
            return
        rf = S.raw_frame(self.t, self.z)
        for i, (ax, nm) in enumerate(zip(self.rax, ('GFP', 'RFP'))):
            if self.raw_ims[i] is None:
                ax.clear()
                lo, hi = _pct_limits(rf[i].astype(float), 1, 99.7)
                self.raw_ims[i] = ax.imshow(rf[i], cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
                ax.set_title(f'native {nm} (registered), z={self.z}', fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                self.raw_ims[i].set_data(rf[i])
        self.rfig.canvas.draw_idle()

    def update_info(self):
        S, t = self.S, self.t
        flags = [k for k, b in FRAME_BAD.items() if (int(np.asarray(S.pp.bad_reason_t)[t]) & b)]
        row = self.tr.iloc[t]
        s = (f"<b>frame {t}</b>  t = {S.t_s[t]:.1f} s  z = {self.z}  frame_ok = {bool(S.frame_ok[t])} {flags}  "
             f"| patch ZNCC {row.get('zncc_patch_mean_t', np.nan):.3f}  speed {row.get('speed', np.nan):.3g}  "
             f"pumping {row.get('pumping', np.nan):.3g}")
        if 'plane' in self.views and self.bad is not None:
            s += f"  | bad samples in plane: {100 * float((self.bad[t] > 0)[S.valid[self.z]].mean()):.1f}%"
        if self.cursor is not None:
            z, y, x = self.cursor
            s += f"  | cursor z={z} y={y} x={x} (valid={bool(S.valid[z, y, x])})"
        if not self.mask_tb.value:
            s += '  | <i>mask off: Q/R0−1 and dRR0_filtered are NaN outside the valid mask in the store</i>'
        self.info.value = s

    # -- traces --
    def _decorate(self, ax):
        S = self.S
        _shade_bad(ax, S)
        _mark_encounter(ax, S)
        return _vline(ax, S.t_s[self.t])

    def draw_traces(self):
        """Behaviour / registration rows (1–4); the signal row (0) is drawn by draw_signal."""
        S, tr = self.S, self.tr
        t = tr['t_s'].to_numpy()
        a_sp, a_pu, a_zn, a_po = self.tax[1:]
        for ax in self.tax[1:]:
            ax.clear()

        def missing(ax, what):
            ax.text(0.5, 0.5, f'no {what} stored', transform=ax.transAxes, ha='center', va='center', color='gray')

        if 'speed' in tr:
            a_sp.plot(t, tr['speed'], lw=0.8, color='tab:blue', label='speed')
            if 'velocity' in tr:
                a_sp.plot(t, tr['velocity'], lw=0.5, color='tab:blue', alpha=0.35, label='velocity')
                a_sp.axhline(0, color='k', lw=0.4)
            a_sp.legend(fontsize=7, loc='upper left', ncol=2)
        else:
            missing(a_sp, 'speed')
        a_sp.set_ylabel('speed', fontsize=8)
        if 'pumping' in tr:
            a_pu.plot(t, tr['pumping'], lw=0.8, color='tab:orange')
        else:
            missing(a_pu, 'pumping')
        a_pu.set_ylabel('pumping', fontsize=8)
        for k, c in (('zncc_patch_mean_t', 'tab:green'), ('zncc_plane_mean', 'tab:olive')):
            if k in tr:
                a_zn.plot(t, tr[k], lw=0.7, color=c, label=k)
        self.zncc_line = None
        if S.pp.has('zncc_tz'):
            self.zncc_line, = a_zn.plot(t, np.asarray(S.pp.zncc_tz, float)[:, self.z], lw=0.6, color='tab:purple',
                                        alpha=0.8, label=f'plane z={self.z}')
        a_zn.legend(fontsize=7, loc='lower left', ncol=3)
        a_zn.set_ylabel('ZNCC', fontsize=8)
        if 'posture_head_curv' in tr:
            a_po.plot(t, tr['posture_head_curv'], lw=0.7, color='tab:purple', label='head curvature')
            if 'posture_body_curv' in tr:
                a_po.plot(t, tr['posture_body_curv'], lw=0.6, color='tab:gray', alpha=0.7, label='body curvature')
            a_po.legend(fontsize=7, loc='upper left', ncol=2)
        else:
            missing(a_po, 'posture')
        a_po.set_ylabel('curvature', fontsize=8)
        a_po.set_xlabel('time (s)')
        self.tcur = [None] + [self._decorate(ax) for ax in self.tax[1:]]
        self.tax[0].set_xlim(t[0], t[-1])

    def draw_signal(self):
        S, ax = self.S, self.tax[0]
        ax.clear()
        t = S.t_s
        m = self.mask_tb.value
        if self.cursor is None:
            for k, c, lab in (('population_dRR0', 'k', 'population dR/R0 (mean of valid voxels)'),
                              ('global_zmip', 'tab:green', 'mean of the dRR0_filtered z-MIP')):
                if k in self.tr:
                    ax.plot(t, self.tr[k], lw=0.8, color=c, label=lab)
            ax.set_title('global signal; click a voxel or a projection pixel above for its traces', fontsize=9)
        else:
            z, y, x = self.cursor
            v, r, c = self.click
            kinds = self.kinds()
            if v != 'plane':
                for k in kinds:
                    arr = S.projections(k)[(self.stat_tb.value, m, v)]
                    y_ = arr[:, c, r] if v == 'w' else arr[:, r, c]            # w-MIP is displayed transposed
                    ax.plot(t, y_, lw=1.0, color=KIND_COLORS[k], label=f'{PANEL_TITLES[v].split(" ")[0]} {self.stat_tb.value} {KIND_LABELS[k]}')
            df = S.voxel_traces(z, y, x, masked=m)
            for k in kinds:
                ax.plot(t, df[KIND_LABELS[k]], lw=0.6 if v != 'plane' else 0.8, color=KIND_COLORS[k],
                        ls='--' if v != 'plane' else '-', alpha=0.7 if v != 'plane' else 1.0,
                        label=f'voxel {KIND_LABELS[k]}')
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                base = np.nanmin([np.nanmin(df[KIND_LABELS[k]]) for k in kinds])
            base = (base if np.isfinite(base) else 0) - 0.05
            for name, col in (('flag_rfp_fast', 'tab:red'), ('flag_rfp_slow', 'tab:orange'), ('flag_patch', 'tab:purple')):
                if name in df and df[name].any():
                    mm = df[name].to_numpy()
                    ax.plot(t[mm], np.full(mm.sum(), base), '|', color=col, label=name[5:])
            pp = S.pp
            sn = np.asarray(pp.snr_map)[z, y, x]
            co = np.asarray(pp.coherence_map)[z, y, x] if pp.has('coherence_map') else np.nan
            er = int(np.asarray(pp.exclude_reason)[z, y, x])
            where = f'{PANEL_TITLES[v].split(" ")[0]} pixel (row {r}, col {c}) → ' if v != 'plane' else ''
            ax.set_title(f'{where}voxel z={z} y={y} x={x}: valid={bool(S.valid[z, y, x])} snr={sn:.2f} coherence={co:.2f} '
                         f'rfp_excess={np.asarray(pp.rfp_excess)[z, y, x]:.2f} exclude={[k for k, b in EXCL.items() if er & b]}',
                         fontsize=8)
        ax.legend(fontsize=7, loc='upper left', ncol=5)
        ax.set_ylabel('signal', fontsize=8)
        self.tcur[0] = self._decorate(ax)
        ax.set_xlim(*self.tax[-1].get_xlim())
        self.tfig.canvas.draw_idle()

    # -- events --
    def on_img_click(self, ev):
        if _toolbar_busy(self.fig) or ev.inaxes is None or ev.xdata is None or ev.button != 1:
            return
        p = next((p for p in self.panels if p['ax'] is ev.inaxes), None)
        if p is None:
            return
        S = self.S
        r, c = int(round(ev.ydata)), int(round(ev.xdata))
        z, y, x = self.cursor or (self.z, S.H // 2, S.W // 2)
        v = p['view']
        if v == 'plane':
            z, y, x = self.z, r, c
        elif v == 'z':
            y, x = int(np.clip(r, 0, S.H - 1)), int(np.clip(c, 0, S.W - 1))
            z = self._z_for_mip_pixel(p['kind'], y, x, z)
        elif v == 'h':
            z, x = r, c
        else:
            y, z = r, c
        z, y, x = int(np.clip(z, 0, S.Z - 1)), int(np.clip(y, 0, S.H - 1)), int(np.clip(x, 0, S.W - 1))
        self.cursor, self.click = (z, y, x), (v, r, c)
        if z != self.z:
            self._busy = True
            self.z_sl.value = z                     # on_z redraws the plane / ZNCC row
            self._busy = False
            self._set_z(z)
        self.draw_signal()
        self.update()

    def _z_for_mip_pixel(self, kind, y, x, z_default):
        """The plane a z-MIP pixel shows: the argmax-z at this frame for a max projection, otherwise the brightest
        valid voxel of the column in the RFP reference."""
        S = self.S
        if self.stat_tb.value == 'max':
            zz = int(S.projections(kind)[('argmax', self.mask_tb.value, 'z')][self.t, y, x])
            if zz >= 0:
                return zz
        col = S.valid[:, y, x]
        if col.any():
            return int(np.argmax(np.where(col, S.ref('rfp_ref')[:, y, x], -np.inf)))
        return z_default

    def on_trace_click(self, ev):
        if _toolbar_busy(self.tfig) or ev.inaxes not in self.tax or ev.xdata is None or ev.button != 1:
            return
        self.fc.value = int(np.argmin(np.abs(self.S.t_s - ev.xdata)))

    def _set_z(self, z):
        self.z = int(z)
        if self.zncc_line is not None:
            self.zncc_line.set_ydata(np.asarray(self.S.pp.zncc_tz, float)[:, self.z])
            self.zncc_line.set_label(f'plane z={self.z}')
            self.tax[3].legend(fontsize=7, loc='lower left', ncol=3)
        if 'plane' in self.views:
            self.raw_ims = [None, None]
            self.rebuild()

    def on_z(self, change):
        if self._busy:
            return
        self._set_z(change['new'])
        self.update()

    def on_layout(self, _=None):
        self.rebuild()
        if self.cursor is not None:
            self.draw_signal()
        self.update()

    def on_content(self, _=None):
        self.ensure_data()
        if self.cursor is not None:
            self.draw_signal()
        self.update()

    def on_mask(self, change):
        self.mask_tb.description = 'mask on' if change['new'] else 'mask off'
        self.draw_contours()
        self.on_content()

    def on_lim(self, _=None):
        lo, hi = float(self.lo.value), float(self.hi.value)
        if hi <= lo or self.norm is None:
            return
        self.norm.vmin, self.norm.vmax = lo, hi
        self.fig.canvas.draw_idle()

    def auto_limits(self):
        vals = [np.asarray(p['im'].get_array(), float).ravel() for p in self.panels]
        lo, hi = _pct_limits(np.concatenate(vals), 1, 99, sym=self.sym_cb.value)
        if hi <= lo:
            hi = lo + 1e-3
        self.hi.value, self.lo.value = float(f'{hi:.4g}'), float(f'{lo:.4g}')   # hi first so lo < hi throughout
        self.on_lim()

    def on_cmap(self, change):
        for p in self.panels:
            p['im'].set_cmap(change['new'])
        self.fig.canvas.draw_idle()

    def on_raw(self, change):
        if hasattr(self, 'raw_box'):
            self.raw_box.layout.display = '' if change['new'] else 'none'
        self.update()

    def widget(self):
        import ipywidgets as W
        self.raw_box = W.VBox([self.rfig.canvas], layout=W.Layout(display='' if self.raw_cb.value else 'none'))
        return W.VBox([
            W.HBox([self.view_tb, self.stat_tb]),
            W.HBox([W.Label('signals:')] + list(self.kind_tb.values()) + [self.z_sl]),
            self.fc.box(),
            W.HBox([self.lo, self.hi, self.auto_btn, self.sym_cb, self.cmap_dd, self.mask_tb, self.flag_cb, self.raw_cb]),
            self.info, self.fig.canvas, self.raw_box,
            W.HTML('<b>signal at the cursor (click an image), speed, pumping, ZNCC, posture</b> — click a row to jump there'),
            self.tfig.canvas])


def frame_scrubber(S: Session, z: Optional[int] = None, view: str = 'z-plane',
                   kinds=('gfp', 'rfp', 'ratio', 'dRR0_filtered'), show_raw: bool = False, lim: float = 0.5):
    """Display a :class:`FrameScrubber` and return it. ``view``: 'z-plane', 'z-MIP', 'h-MIP', 'w-MIP' or
    'all three'; ``kinds`` from ``KIND_LABELS``."""
    from IPython.display import display
    fs = FrameScrubber(S, z=z, kinds=kinds, view=view, show_raw=show_raw, lim=lim)
    display(fs.widget())
    return fs


# ----------------------------------------------------------------------------- time-series views (plotly)
def _plotly_rows(S: Session, panels: list, title: str, height: int = 900):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[p['title'] for p in panels], row_heights=[p.get('h', 1) for p in panels])
    for i, p in enumerate(panels, 1):
        if p.get('image') is not None:
            img = p['image']
            fig.add_trace(go.Heatmap(z=img.T, x=S.t_s, y=np.arange(img.shape[1]), colorscale=p.get('cmap', 'Magma'),
                                     zmin=p.get('zmin'), zmax=p.get('zmax'), showscale=False, name=p['title']), row=i, col=1)
            fig.update_yaxes(autorange='reversed', row=i, col=1)
        for name, y in p.get('lines', []):
            fig.add_trace(go.Scatter(x=S.t_s[:len(y)], y=y, name=name, mode='lines', line=dict(width=1)), row=i, col=1)
    if S.enc is not None:
        fig.add_vline(x=S.t_s[S.enc], line=dict(color='red', dash='dash', width=1))
    bad = np.flatnonzero(~S.frame_ok)
    for b in bad[:200]:
        fig.add_vrect(x0=S.t_s[b] - 0.5 / S.fps, x1=S.t_s[b] + 0.5 / S.fps, fillcolor='black', opacity=0.1, line_width=0)
    fig.update_layout(height=height, title=title, hovermode='x unified', margin=dict(l=40, r=20, t=60, b=30))
    fig.update_xaxes(title_text='time (s)', row=len(panels), col=1)
    return fig


def kymograph_view(S: Session):
    """5-HT kymograph (mean dRR0_filtered per A-P column) over the body-angle kymograph, head curvature,
    registration quality and locomotion. Hover gives the values; zoom is shared."""
    pp, tr = S.pp, S.traces()
    with np.errstate(all='ignore'):
        kymo = np.asarray(pp.kymo_ap_t, float) if pp.has('kymo_ap_t') else np.nanmean(np.asarray(pp.zmip), 1)
    lo, hi = _pct_limits(kymo, 2, 98)
    panels = [{'title': 'kymograph: mean dRR0_filtered per A-P column (anterior at top)', 'image': kymo, 'zmin': lo, 'zmax': hi, 'h': 2.2}]
    if pp.has('beh_posture_angles'):
        a = np.asarray(pp.beh_posture_angles, float)
        with np.errstate(all='ignore'):
            a = a - np.nanmean(a, 1, keepdims=True)
        lim = float(np.nanpercentile(np.abs(a), 98))
        panels.append({'title': 'body angle along the NIR spline (head → tail), per volume', 'image': a, 'cmap': 'RdBu', 'zmin': -lim, 'zmax': lim, 'h': 1.8})
    lines = [(k, tr[k].to_numpy()) for k in ('posture_head_curv', 'posture_body_curv') if k in tr]
    panels.append({'title': 'posture', 'lines': lines, 'h': 1})
    lines = [(k, tr[k].to_numpy()) for k in ('zncc_patch_mean_t', 'zncc_plane_mean', 'invalid_frac_t') if k in tr]
    panels.append({'title': 'registration quality (patch / plane ZNCC) and invalid-sample fraction', 'lines': lines, 'h': 1})
    lines = [(k, tr[k].to_numpy()) for k in ('speed', 'pumping', 'population_dRR0', 'null_region_t') if k in tr]
    panels.append({'title': 'speed, pumping, population dR/R0, null region', 'lines': lines, 'h': 1})
    pc = (S.meta.get('posture_coupling') or {}).get('all') or {}
    title = f"{os.path.basename(S.out_dir)} [{S.tag or 'finetuned'}]  posture coupling median {pc.get('median', float('nan')):.2f} (null {pc.get('null_median', float('nan')):.2f})"
    return _plotly_rows(S, panels, title, height=1000)


def frames_view(S: Session):
    """Frame-level QC: bad-frame reasons, per-plane ZNCC heat map, global channel levels (startup transient),
    invalid-sample fraction."""
    pp, tr = S.pp, S.traces()
    br = np.asarray(pp.bad_reason_t).astype(int)
    lines = [(k, ((br & b) > 0).astype(float) * (i + 1)) for i, (k, b) in enumerate(FRAME_BAD.items())]
    panels = [{'title': 'bad-frame reasons (stacked levels)', 'lines': lines, 'h': 0.8},
              {'title': 'per-plane RFP ZNCC vs reference', 'image': np.asarray(pp.zncc_tz, float), 'cmap': 'Viridis',
               'zmin': float(np.nanpercentile(np.asarray(pp.zncc_tz, float), 1)), 'zmax': 1.0, 'h': 1.5},
              {'title': 'global GFP / RFP (relative to median): startup flash shows here', 'h': 1,
               'lines': [(k, tr[k].to_numpy() / np.nanmedian(tr[k].to_numpy())) for k in ('global_gfp', 'global_rfp') if k in tr]},
              {'title': 'invalid / missing / bad-sample fractions', 'h': 1,
               'lines': [(k, tr[k].to_numpy()) for k in ('invalid_frac_t', 'missing_frac_t', 'bad_sample_frac_t') if k in tr]}]
    return _plotly_rows(S, panels, 'frame QC', height=850)


def roi_view(S: Session, signal: str = 'dRR0_filtered'):
    """Mean trace per hand-drawn ROI plus the null (no-release) region; the null region should stay flat."""
    df = S.roi_traces(signal)
    cols = [c for c in df.columns if c not in ('t_s', 'frame_ok')]
    panels = [{'title': f'{signal}: ROI means (weighted by 1/noise)', 'lines': [(c, df[c].to_numpy()) for c in cols], 'h': 2}]
    tr = S.traces()
    panels.append({'title': 'speed / pumping', 'lines': [(k, tr[k].to_numpy()) for k in ('speed', 'pumping') if k in tr], 'h': 1})
    return _plotly_rows(S, panels, 'ROI traces', height=600)


def rfp_modes_view(S: Session, n: int = 4):
    """Temporal RFP modes (the shared registration / defocus nuisance) next to posture."""
    pp, tr = S.pp, S.traces()
    if not pp.has('rfp_mode_t'):
        print('no rfp_mode_t stored (correction without RFP modes)'); return None
    M = np.asarray(pp.rfp_mode_t, float)
    panels = [{'title': f'RFP mode {i + 1}', 'lines': [(f'mode {i + 1}', M[:, i])], 'h': 1} for i in range(min(n, M.shape[1]))]
    panels.append({'title': 'posture (head curvature, PC1) and patch ZNCC', 'h': 1,
                   'lines': [(k, tr[k].to_numpy()) for k in ('posture_head_curv', 'posture_pc1', 'zncc_patch_mean_t') if k in tr]})
    return _plotly_rows(S, panels, 'RFP temporal modes', height=200 * len(panels))


# ----------------------------------------------------------------------------- mask / map view
MAPS = ['exclude_reason', 'snr_map', 'coherence_map', 'rfp_excess', 'patch_bad_frac', 'bad_sample_frac', 'nuisance_var_frac',
        'R0_pre', 'R0_pct', 'R0_pre_voxel', 'R0_pct_voxel', 'gfp_ref', 'rfp_ref', 'weight', 'noise_total', 'noise_map',
        'beta_motion', 'beta_zncc', 'beta_grfp', 'finite_frac', 'tissue_frac']


def mask_view(S: Session, z: Optional[int] = None):
    """Per-plane maps with the valid-mask contour: exclusion reasons (categorical) and every stored QC map.
    The table lists how much tissue each reason removes."""
    import ipywidgets as W
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from IPython.display import display
    maps = [m for m in MAPS if S.pp.has(m)]
    if S.pp.has('rfp_mode_loading'):
        maps += [f'rfp_mode_loading[{i}]' for i in range(np.asarray(S.pp.rfp_mode_loading).shape[0])]
    z_sl = W.IntSlider(int(z if z is not None else S.Z // 2), 0, S.Z - 1, description='z', continuous_update=False)
    m_dd = W.Dropdown(options=maps, value='exclude_reason', description='map')
    log_cb = W.Checkbox(False, description='log colour')
    with plt.ioff():
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={'width_ratios': [3, 1]})
    fig.canvas.header_visible = False
    names = list(EXCL)
    cmap = ListedColormap(['#dddddd'] + list(plt.get_cmap('tab20').colors[:len(names)]))

    def draw(_=None):
        zz = int(z_sl.value); name = m_dd.value
        ax[0].clear(); ax[1].clear()
        if name == 'exclude_reason':
            er = np.asarray(S.pp.exclude_reason)[zz].astype(int)
            first = np.zeros_like(er)
            for i, k in enumerate(names):            # lowest set bit = first reason
                first = np.where((first == 0) & ((er & EXCL[k]) > 0), i + 1, first)
            im = ax[0].imshow(first, cmap=cmap, vmin=-0.5, vmax=len(names) + 0.5, interpolation='nearest')
            cb = fig.colorbar(im, ax=ax[0], ticks=range(len(names) + 1), fraction=0.03)
            cb.ax.set_yticklabels(['valid'] + names, fontsize=7)
            counts = [int(((er & EXCL[k]) > 0).sum()) for k in names]
            ax[1].barh(names, counts, color=cmap.colors[1:]); ax[1].invert_yaxis(); ax[1].set_title(f'voxels per reason, z={zz}', fontsize=9)
        else:
            if name.startswith('rfp_mode_loading'):
                k = int(name.split('[')[1][:-1]); x = np.asarray(S.pp.rfp_mode_loading)[k, zz].astype(float)
            else:
                x = np.asarray(getattr(S.pp, name))[zz].astype(float)
            xv = np.where(S.valid[zz] | (name in ('gfp_ref', 'rfp_ref', 'tissue_frac', 'finite_frac')), x, np.nan)
            sym = name.startswith('beta') or name.startswith('rfp_mode')
            lo, hi = _pct_limits(xv, 1, 99, sym=sym)
            norm = None
            if log_cb.value and not sym and hi > 0:
                from matplotlib.colors import LogNorm
                norm = LogNorm(max(lo, hi * 1e-3), hi); lo = hi = None
            im = ax[0].imshow(xv, cmap='RdBu_r' if sym else 'viridis', vmin=lo, vmax=hi, norm=norm, interpolation='nearest')
            fig.colorbar(im, ax=ax[0], fraction=0.03)
            f = xv[np.isfinite(xv)]
            ax[1].hist(f, bins=60, color='tab:blue'); ax[1].set_title(f'{name} over valid voxels, z={zz}: median {np.median(f):.3g}' if f.size else name, fontsize=9)
        ax[0].contour(S.valid[zz], levels=[0.5], colors='lime', linewidths=0.5)
        ax[0].set_title(f'{name}  z={zz}', fontsize=10); ax[0].set_xticks([]); ax[0].set_yticks([])
        fig.canvas.draw_idle()

    draw()
    for w in (z_sl, m_dd, log_cb):
        w.observe(draw, 'value')
    display(W.VBox([W.HBox([z_sl, m_dd, log_cb]), fig.canvas]))
    return S.exclusion_table()


# ----------------------------------------------------------------------------- baseline view
def baseline_view(S: Session, z: Optional[int] = None):
    """Baseline checks: per-voxel vs regional/group R0, the pre-encounter distribution of dR/R0 (should centre on 0
    for the primary baseline), and the per-frame population median."""
    import matplotlib.pyplot as plt
    zz = int(z if z is not None else S.Z // 2)
    pp = S.pp
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    v = S.valid[zz]
    for a, name in zip(ax[0], ('R0_pre_voxel', 'R0_pre', 'R0_pct')):
        if pp.has(name):
            x = np.where(v, np.asarray(getattr(pp, name))[zz], np.nan)
            lo, hi = _pct_limits(x, 1, 99)
            im = a.imshow(x, cmap='viridis', vmin=lo, vmax=hi, interpolation='nearest'); fig.colorbar(im, ax=a, fraction=0.03)
        a.set_title(f'{name} z={zz}', fontsize=9); a.set_xticks([]); a.set_yticks([])
    d = S.rel_plane('dRR0_filtered', zz)
    pre = np.arange(S.T) < (S.enc if S.enc is not None else S.T)
    ok = S.frame_ok
    with np.errstate(all='ignore'):
        ax[1, 0].hist(d[pre & ok][:, v].ravel(), bins=100, range=(-1, 1.5), color='tab:blue', alpha=0.7, label='pre-encounter (or all)')
        if S.enc is not None:
            ax[1, 0].hist(d[~pre & ok][:, v].ravel(), bins=100, range=(-1, 1.5), color='tab:red', alpha=0.5, label='post-encounter')
        ax[1, 0].axvline(0, color='k'); ax[1, 0].legend(fontsize=8); ax[1, 0].set_title('dRR0_filtered distribution (this plane)', fontsize=9)
        med = np.nanmedian(d[:, v], axis=1)
        ax[1, 1].plot(S.t_s, med, lw=0.8); _mark_encounter(ax[1, 1], S); ax[1, 1].axhline(0, color='k', lw=0.5)
        ax[1, 1].set_title('per-frame median dRR0_filtered over valid voxels (plane)', fontsize=9); ax[1, 1].set_xlabel('time (s)')
        if pp.has('R0_pre_voxel') and pp.has('R0_pre'):
            r = (np.asarray(pp.R0_pre_voxel)[zz] / np.asarray(pp.R0_pre)[zz])[v]
            ax[1, 2].hist(r[np.isfinite(r)], bins=80, color='tab:gray'); ax[1, 2].axvline(1, color='k')
            ax[1, 2].set_title('per-voxel R0 / regional R0 (spread = noise the pooling removed)', fontsize=9)
    fig.suptitle(f"baseline source: {pp.baseline_source}  space: {S.params.get('baseline_space')}  percentile: {S.params.get('baseline_percentile')}", fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- GFP-only vs ratio test
def gfp_only_test(S: Session, z: Optional[int] = None, hp_hz: float = 1 / 60.0, lp_hz: float = 0.2) -> pd.DataFrame:
    """Is the non-ratiometric signal cleaner than the ratio? Per valid voxel of one plane, for
    G/Gref−1 (GFP only), R/Rref−1 (what the ratio divides by), Q/R0−1 (stored corrected ratio) and dRR0_filtered:
    the fast-band std (noise), the slow-band std (what analyses see), and the |correlation| of the slow band with
    the registration quality (patch ZNCC) and with head curvature, for all good frames and pre / post encounter.
    On a GFP control everything is artifact, so the smallest slow-band std and the smallest |r| win; on a sensor
    the slow-band std also contains signal, so compare the |r| columns and the null-region rows."""
    from scipy.ndimage import gaussian_filter1d
    zz = int(z if z is not None else S.Z // 2)
    v = S.valid[zz]
    ok = S.frame_ok.copy()
    tr = S.traces()
    sig = {'G/Gref−1 (GFP only)': S.rel_plane('gfp', zz), 'R/Rref−1 (RFP)': S.rel_plane('rfp', zz),
           'Q/R0−1 (corrected ratio)': S.rel_plane('ratio', zz), 'dRR0_filtered': S.rel_plane('dRR0_filtered', zz)}
    sig['G/R / R0 − 1 (plain ratio)'] = S.rel_plane('plain_ratio', zz)
    covs = {k: tr[k].to_numpy() for k in ('zncc_patch_mean_t', 'posture_head_curv', 'speed') if k in tr}
    covs = {k: highpass(np.where(ok, c, np.nan).astype(np.float32), S.fps, hp_hz) for k, c in covs.items()}
    pre = np.arange(S.T) < (S.enc if S.enc is not None else S.T)
    null = np.asarray(S.pp.null_mask, bool)[zz] & v if S.pp.has('null_mask') else np.zeros_like(v)
    rows = []
    sig_lp = max(1.0, S.fps / (2 * np.pi * lp_hz))
    for name, X in sig.items():
        Y = X[:, v].astype(np.float32)
        Y = np.where(ok[:, None], Y, np.nan)
        Yh = highpass(Y, S.fps, hp_hz)                                   # remove slow drift
        Ylp = gaussian_filter1d(np.nan_to_num(Yh), sig_lp, axis=0); Ylp[~np.isfinite(Yh)] = np.nan
        fast = Yh - Ylp
        for win, rows_sel in (('all', ok), ('pre', ok & pre), ('post', ok & ~pre)):
            if rows_sel.sum() < 30:
                continue
            with np.errstate(all='ignore'):
                r = {'signal': name, 'window': win, 'n_frames': int(rows_sel.sum()),
                     'fast_std': float(np.nanmedian(np.nanstd(fast[rows_sel], 0))),
                     'slow_std': float(np.nanmedian(np.nanstd(Ylp[rows_sel], 0))),
                     'slow_std_null_region': float(np.nanmedian(np.nanstd(Ylp[rows_sel][:, null[v]], 0))) if null.any() else np.nan}
                for ck, c in covs.items():
                    cc = np.where(rows_sel, c, np.nan)
                    rr = np.array([abs(nan_corr(Ylp[:, i], cc)) for i in range(0, Y.shape[1], max(1, Y.shape[1] // 400))])
                    r[f'|r| {ck}'] = float(np.nanmedian(rr))
            rows.append(r)
    df = pd.DataFrame(rows)
    return df.set_index(['window', 'signal']).sort_index()


# ----------------------------------------------------------------------------- behaviour vs global signal
BEH_ROWS = (('speed', 'Speed\n(mm/s)'), ('velocity', 'Vel.\n(mm/s)'), ('mean_abs_angle', 'Mean |ang|\n(rad)'),
            ('head_angle', 'Head ang\n(rad)'), ('pumping', 'pumps/sec'))
SIGNAL_STYLE = {'global_zmip': ('#41AF5B', 2.0, 'mean of z-MIP (old mip_1d)'),
                'population_dRR0': ('k', 1.0, 'mean of valid voxels')}


def behavior_view(S: Session, signals=('global_zmip', 'population_dRR0'), rois=None, x: str = 'encounter',
                  rev_thresh: float = 0.2, figsize=(13, 8)):
    """Behaviour stacked over the global ΔR/R (the plot of the old ``preprocess_qc_dash.ipynb``), from the
    stored ``beh_*`` traces: speed, velocity, mean |body angle|, head angle (mean of the first 10 spline
    angles), pumping, and the global signal: the mean of the dRR0_filtered z-MIP (the old definition; a z-max is
    biased upward on noisy data) and the mean over valid voxels. ``rois``: ROI names (``S.rois``) to add.
    Grey = reversal (fraction > ``rev_thresh``), light = bad frames, dashed = encounter. ``x``: 'encounter'
    (time from encounter) or 'time'."""
    import matplotlib.pyplot as plt
    tr = S.traces()
    t0 = S.t_s[S.enc] if (x == 'encounter' and S.enc is not None) else 0.0
    xx = tr['t_s'].to_numpy() - t0
    rows = [(k, lab) for k, lab in BEH_ROWS if k in tr and np.isfinite(tr[k]).any()]
    skipped = [k for k, _ in BEH_ROWS if (k, dict(BEH_ROWS)[k]) not in rows]
    if skipped:
        print(f'no data for: {skipped}')
    lines = [(k, tr[k].to_numpy()) + SIGNAL_STYLE.get(k, (None, 1.0, k)) for k in signals if k in tr]
    if rois:
        rt = S.roi_traces()
        lines += [(r, rt[r].to_numpy(), None, 1.0, f'ROI {r}') for r in rois if r in rt]
    fig, axes = plt.subplots(len(rows) + 1, 1, figsize=figsize, sharex=True,
                             gridspec_kw={'height_ratios': [1] * len(rows) + [2]})
    axes = np.atleast_1d(axes)
    for ax, (k, lab) in zip(axes, rows):
        ax.plot(xx, tr[k], c='k', lw=0.8)
        ax.set_ylabel(lab, fontsize=9)
        if k == 'velocity':
            ax.axhline(0, color='gray', lw=0.5)
    sax = axes[-1]
    for k, y, c, lw, lab in lines:
        sax.plot(xx, y, c=c, lw=lw, label=lab)
    sax.set_ylabel('ΔR/R')
    # sax.legend(fontsize=8, loc='upper left')
    rev = S.reversals() > rev_thresh
    for ax in axes:
        ax.fill_between(xx, 0, 1, where=rev, transform=ax.get_xaxis_transform(), color='gray', alpha=0.3, lw=0)
        ax.fill_between(xx, 0, 1, where=~S.frame_ok, transform=ax.get_xaxis_transform(), color='red', alpha=0.06, lw=0)
        if S.enc is not None:
            ax.axvline(S.t_s[S.enc] - t0, c='k', ls='--', lw=1)
        ax.set_xlim(xx[0], xx[-1])
    sax.set_xlabel('Time from encounter (s)' if t0 else 'Time (s)')
    fig.suptitle(f"{os.path.basename(S.out_dir)} [{S.tag or 'finetuned'}]  grey = reversal ({S.rev_source}), "
                 f"red tint = bad frames", fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- RFP anatomy + profiles
PROFILE_VIEWS = OrderedDict([('z-plane', ('y', 'x')), ('z-MIP', ('y', 'x')), ('h-MIP', ('z', 'x')), ('w-MIP', ('z', 'y'))])
PROFILE_SOURCES = ('reference (rfp_ref_native)', 'native frame (registered zarr)', 'binned extract rfp')


def sample_profile(img: np.ndarray, pts_px: np.ndarray, width_px: float = 1.0, row_um: float = 1.0,
                   col_um: float = 1.0):
    """Intensity along a polyline through ``img`` (bilinear), averaged across a perpendicular band.

    ``pts_px``: (n, 2) vertices as (row, col) pixel coordinates; ``width_px``: band width in pixels of the finer
    axis (1 = the line only). Sampling is at one fine-pixel steps in physical units, so anisotropic images
    (h-/w-MIP: z step 1.08 µm vs 0.36 µm in xy) are handled. Returns (distance_um, values). For an isotropic
    image this matches ``skimage.measure.profile_line(img, a, b, linewidth=round(width_px), order=1)``."""
    from scipy.ndimage import map_coordinates
    cal = np.array([row_um, col_um], float)
    P = np.asarray(pts_px, float) * cal                                    # vertices in µm
    step = float(min(row_um, col_um))
    k = max(1, int(round(width_px)))
    offs = (np.arange(k) - (k - 1) / 2.0) * step
    dist, vals, d0 = [], [], 0.0
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        L = float(np.hypot(*(b - a)))
        if L == 0:
            continue
        n = int(np.ceil(L / step)) + 1
        s = np.linspace(0, 1, n)[(1 if dist else 0):]                     # drop the shared vertex
        tang = (b - a) / L
        nrm = np.array([-tang[1], tang[0]])
        cen = a[None] + s[:, None] * (b - a)[None]                         # (m, 2) µm
        pts = cen[None] + offs[:, None, None] * nrm[None, None]            # (k, m, 2)
        px = pts / cal
        v = map_coordinates(np.asarray(img, float), [px[..., 0].ravel(), px[..., 1].ravel()], order=1,
                            mode='constant', cval=np.nan).reshape(k, -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            vals.append(np.nanmean(v, axis=0))
        dist.append(d0 + s * L)
        d0 += L
    if not dist:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(dist), np.concatenate(vals)


def _normalise(y, mode):
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if mode == 'min-max':
            lo, hi = np.nanmin(y), np.nanmax(y)
            return (y - lo) / (hi - lo) if hi > lo else y * 0
        if mode == 'z-score':
            s = np.nanstd(y)
            return (y - np.nanmean(y)) / s if s > 0 else y * 0
    return y


class RfpProfileTool:
    """Scrub the RFP channel (time-averaged native reference, native registered frames, or the binned extract)
    as a z-plane or a z-, h- or w-MIP, and draw intensity profiles on it.

    Drawing: left-click adds a vertex to the current polyline, double-click (or *finish*) closes it, right-click
    removes the last vertex. Profiles are stored in µm (xy = native pixel × 0.36, z = plane × 1.08), so the same
    profile resamples on every source; it is shown in the view it was drawn in (a z-plane profile follows the z
    slider). The profile plot shows intensity vs distance with landmarks (``find_peaks``); *stability over time*
    resamples the last profile across frames (kymograph + per-frame r with the time-mean profile), to judge
    whether a profile is stable enough within a worm to anchor a rough registration across worms. Profiles
    save to / load from JSON (default ``preprocess[_tag]/qc/rfp_profiles.json``)."""

    def __init__(self, S: Session, z: Optional[int] = None, source: str = PROFILE_SOURCES[0], view: str = 'z-MIP'):
        import ipywidgets as W
        import matplotlib.pyplot as plt
        self.S = S
        ref = S.pp.rfp_ref_native if S.pp.has('rfp_ref_native') else S.E.rfp_ref_native
        self.ref = np.asarray(ref, np.float32)                               # (Z, Hn, Wn)
        self.Zn, self.Hn, self.Wn = self.ref.shape
        self._vols = OrderedDict()
        self.profiles, self.pending = [], []
        self.colors = list(plt.get_cmap('tab10').colors)
        sources = [s for s in PROFILE_SOURCES if not (s.startswith('native frame') and S.raw is None)]

        self.fc = _FrameControls(S.T, S.enc or 0, S.enc)
        self.src_dd = W.Dropdown(options=sources, value=source if source in sources else sources[0],
                                 description='source', layout=W.Layout(width='340px'))
        self.view_tb = W.ToggleButtons(options=list(PROFILE_VIEWS), value=view, style={'button_width': '70px'})
        self.stat_tb = W.ToggleButtons(options=['max', 'mean'], value='max', style={'button_width': '50px'})
        self.z_sl = W.IntSlider(int(z if z is not None else S.Z // 2), 0, S.Z - 1, description='z',
                                continuous_update=False)
        self.lo = W.FloatText(0.0, description='lo', layout=W.Layout(width='150px'))
        self.hi = W.FloatText(1.0, description='hi', layout=W.Layout(width='150px'))
        self.auto_btn = W.Button(description='auto lo/hi', layout=W.Layout(width='90px'))
        self.gamma = W.FloatSlider(1.0, min=0.2, max=2.0, step=0.05, description='gamma', continuous_update=False)
        self.cmap_dd = W.Dropdown(options=['gray', 'magma', 'viridis', 'inferno'], value='gray',
                                  layout=W.Layout(width='90px'))
        self.flipx = W.ToggleButton(False, description='flip x', layout=W.Layout(width='70px'))
        self.flipy = W.ToggleButton(False, description='flip y', layout=W.Layout(width='70px'))
        self.width = W.FloatSlider(1.8, min=0.36, max=15.0, step=0.36, description='width µm', continuous_update=False)
        self.norm_tb = W.ToggleButtons(options=['raw', 'min-max', 'z-score'], value='min-max',
                                       style={'button_width': '65px'})
        self.prom = W.FloatSlider(0.1, min=0.0, max=0.6, step=0.01, description='peak prom.', continuous_update=False,
                                  tooltip='landmark prominence as a fraction of the profile range')
        self.btns = {}
        for name, fn in (('finish', self.finish), ('undo point', self.undo_point), ('delete last', self.delete_last),
                         ('clear', self.clear), ('save', self.save), ('load', self.load),
                         ('stability over time', self.stability)):
            b = W.Button(description=name, layout=W.Layout(width='auto'))
            b.on_click(lambda _, fn=fn: fn())
            self.btns[name] = b
        self.path = W.Text(os.path.join(S.pre_dir, 'qc', 'rfp_profiles.json'), description='json',
                           layout=W.Layout(width='600px'))
        self.stride = W.BoundedIntText(5, min=1, max=200, description='stride', layout=W.Layout(width='150px'),
                                       tooltip='every n-th frame for the stability scan (native: one chunk read per frame)')
        self.info = W.HTML()
        self.landmarks = W.HTML()

        with plt.ioff():
            self.fig, (self.ax, self.cax) = plt.subplots(1, 2, figsize=(12, 5),
                                                         gridspec_kw={'width_ratios': [50, 1], 'wspace': 0.02})
            self.pfig, self.pax = plt.subplots(figsize=(12, 3.2))
            self.sfig, self.sax = plt.subplots(2, 1, figsize=(12, 4.5), gridspec_kw={'height_ratios': [2, 1]})
        _quiet_canvas(self.fig, self.pfig, self.sfig)
        for a in self.sax:
            a.set_axis_off()
        self.sax[0].text(0.5, 0.5, 'press "stability over time" to scan the last profile across frames',
                         ha='center', va='center', transform=self.sax[0].transAxes, color='gray')
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.fc.on_key)

        self.rebuild()
        self.fc.observe(lambda _: self.refresh())
        self.z_sl.observe(lambda _: self.refresh(), 'value')
        self.stat_tb.observe(lambda _: self.refresh(), 'value')
        for w in (self.src_dd, self.view_tb):
            w.observe(lambda _: self.rebuild(), 'value')
        for w in (self.lo, self.hi, self.gamma):
            w.observe(lambda _: self.apply_norm(), 'value')
        self.auto_btn.on_click(lambda _: self.auto_limits())
        self.cmap_dd.observe(lambda c: (self.im.set_cmap(c['new']), self.fig.canvas.draw_idle()), 'value')
        for w in (self.flipx, self.flipy):
            w.observe(lambda _: self.apply_flip(), 'value')
        for w in (self.width, self.norm_tb, self.prom):
            w.observe(lambda _: self.draw_profiles(), 'value')

    # -- geometry: pixel <-> µm for the current source / view --
    @property
    def binned(self) -> bool:
        return self.src_dd.value.startswith('binned')

    @property
    def axes_rc(self):
        return PROFILE_VIEWS[self.view_tb.value]

    def cal(self, axis: str):
        """(µm per pixel, µm offset) of one image axis; µm = pixel × step + offset. Binned pixel b covers native
        pixels b·bin … b·bin+bin−1, so its centre is at native (b·bin + (bin−1)/2)."""
        if axis == 'z':
            return Z_UM, 0.0
        if self.binned:
            b = self.S.bin_hw
            return PIX_UM * b, PIX_UM * (b - 1) / 2.0
        return PIX_UM, 0.0

    def to_px(self, pts_um):
        (rs, ro), (cs, co) = (self.cal(a) for a in self.axes_rc)
        P = np.asarray(pts_um, float).reshape(-1, 2)
        return np.c_[(P[:, 0] - ro) / rs, (P[:, 1] - co) / cs]

    def to_um(self, r, c):
        (rs, ro), (cs, co) = (self.cal(a) for a in self.axes_rc)
        return [r * rs + ro, c * cs + co]

    # -- images --
    def _native(self, t: int) -> np.ndarray:
        if t not in self._vols:
            self._vols[t] = np.asarray(self.S.raw[int(t), 1], np.float32)          # channel 1 = RFP
            while len(self._vols) > 16:
                self._vols.popitem(last=False)
        else:
            self._vols.move_to_end(t)
        return self._vols[t]

    def _project(self, vol, view):
        f = np.nanmax if self.stat_tb.value == 'max' else np.nanmean          # the reference has NaN voxels
        z = int(self.z_sl.value)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return self._project_with(vol, view, f, z)

    @staticmethod
    def _project_with(vol, view, f, z):
        return {'z-plane': lambda: vol[z], 'z-MIP': lambda: f(vol, 0), 'h-MIP': lambda: f(vol, 1),
                'w-MIP': lambda: f(vol, 2)}[view]()

    def image(self, t: Optional[int] = None, view: Optional[str] = None) -> np.ndarray:
        t = self.fc.value if t is None else int(t)
        view = view or self.view_tb.value
        src = self.src_dd.value
        if src.startswith('reference'):
            return self._project(self.ref, view)
        if src.startswith('native'):
            return self._project(self._native(t), view)
        return self.binned_stack(view)[t]

    def binned_stack(self, view):
        """(T, rows, cols) binned RFP intensity for a view (plane: cached plane; MIPs: ``projections('rfp_raw')``)."""
        S = self.S
        if view == 'z-plane':
            return S.plane('rfp', int(self.z_sl.value))
        P = S.projections('rfp_raw', progress=lambda z, Z: self._msg(f'binned RFP projections: plane {z + 1}/{Z} …'))
        return P[(self.stat_tb.value, False, {'z-MIP': 'z', 'h-MIP': 'h', 'w-MIP': 'w'}[view])]

    def _msg(self, s):
        self.info.value = f'<i>{s}</i>'

    # -- drawing --
    def rebuild(self):
        self.fc.set_disabled(self.src_dd.value.startswith('reference'))
        img = self.image()
        ra, ca = self.axes_rc
        aspect = self.cal(ra)[0] / self.cal(ca)[0]
        self.ax.clear()
        self.cax.clear()
        self.im = self.ax.imshow(img, cmap=self.cmap_dd.value, interpolation='nearest', aspect=aspect)
        self.cbar = self.fig.colorbar(self.im, cax=self.cax)                # fixed axis: one colour bar, no shrinking
        self.cax.tick_params(labelsize=7)
        self.ax.set_xlabel(f'{ca} (px)', fontsize=8); self.ax.set_ylabel(f'{ra} (px)', fontsize=8)
        self.ax.tick_params(labelsize=7)
        h, w = img.shape
        height = float(np.clip(12 * (h * aspect) / w * 0.95 + 0.6, 2.5, 9))
        self.fig.set_size_inches(12, height, forward=True)
        self.overlays = []
        self.auto_limits(draw=False)
        self.apply_flip(draw=False)
        self.refresh()

    def apply_norm(self, draw=True):
        from matplotlib.colors import Normalize, PowerNorm
        lo, hi, g = float(self.lo.value), float(self.hi.value), float(self.gamma.value)
        if hi <= lo:
            return
        self.im.set_norm(Normalize(lo, hi) if abs(g - 1) < 1e-6 else PowerNorm(g, lo, hi, clip=True))
        if draw:
            self.fig.canvas.draw_idle()

    def auto_limits(self, draw=True):
        lo, hi = _pct_limits(np.asarray(self.im.get_array(), float), 0.5, 99.8)
        if hi <= lo:
            hi = lo + 1
        self._set_lims(lo, hi)
        self.apply_norm(draw)

    def _set_lims(self, lo, hi):
        # set without triggering two redraws with an invalid (lo >= hi) intermediate state
        if hi > self.hi.value:
            self.hi.value = float(f'{hi:.5g}'); self.lo.value = float(f'{lo:.5g}')
        else:
            self.lo.value = float(f'{lo:.5g}'); self.hi.value = float(f'{hi:.5g}')

    def apply_flip(self, draw=True):
        h, w = self.im.get_array().shape
        self.ax.set_xlim((w - 0.5, -0.5) if self.flipx.value else (-0.5, w - 0.5))
        self.ax.set_ylim((-0.5, h - 0.5) if self.flipy.value else (h - 0.5, -0.5))
        if draw:
            self.fig.canvas.draw_idle()

    def refresh(self):
        """New frame / z / statistic: update the image, the overlays and the profiles."""
        self.im.set_data(self.image())
        self.draw_overlays(draw=False)
        self.draw_profiles()
        S, t = self.S, self.fc.value
        timed = not self.src_dd.value.startswith('reference')
        self.info.value = (f"{self.src_dd.value} · {self.view_tb.value}"
                           + (f" (z={self.z_sl.value})" if self.view_tb.value == 'z-plane' else f" ({self.stat_tb.value})")
                           + (f" · <b>frame {t}</b> t = {S.t_s[t]:.1f} s frame_ok = {bool(S.frame_ok[t])}" if timed else '')
                           + f" · {len(self.visible())} profile(s) in this view, {len(self.profiles)} total"
                           + (f" · drawing: {len(self.pending)} point(s)" if self.pending else ''))
        self.fig.canvas.draw_idle()

    def visible(self):
        return [p for p in self.profiles if p['view'] == self.view_tb.value]

    def draw_overlays(self, draw=True):
        for a in self.overlays:
            a.remove()
        self.overlays = []
        for p in self.visible():
            px = self.to_px(p['pts_um'])
            self.overlays += self.ax.plot(px[:, 1], px[:, 0], '-', color=p['color'], lw=1.2)
            self.overlays.append(self.ax.text(px[0, 1], px[0, 0], p['name'], color=p['color'], fontsize=8,
                                              ha='right', va='bottom'))
        if self.pending:
            px = self.to_px(self.pending)
            self.overlays += self.ax.plot(px[:, 1], px[:, 0], '--o', color='cyan', lw=1, ms=3)
        if draw:
            self.fig.canvas.draw_idle()

    def width_px(self):
        """Band width in samples of the finer image axis."""
        return self.width.value / min(self.cal(a)[0] for a in self.axes_rc)

    def sample(self, p, img=None):
        img = self.image() if img is None else img
        (rs, _), (cs, _) = (self.cal(a) for a in self.axes_rc)
        return sample_profile(img, self.to_px(p['pts_um']), self.width_px(), rs, cs)

    def draw_profiles(self):
        from scipy.signal import find_peaks
        ax = self.pax
        ax.clear()
        img = self.image()
        rows = []
        for p in self.visible():
            d, y = self.sample(p, img)
            if d.size < 3:
                continue
            yn = _normalise(y, self.norm_tb.value)
            ax.plot(d, yn, color=p['color'], lw=1.2, label=p['name'])
            mm = _normalise(y, 'min-max')
            ok = np.isfinite(mm)
            pk, _ = find_peaks(np.where(ok, mm, 0), prominence=self.prom.value) if ok.any() else (np.array([], int), {})
            ax.plot(d[pk], yn[pk], 'v', color=p['color'], ms=5)
            rows.append(f"<tr><td style='color:{_hex(p['color'])}'><b>{p['name']}</b></td><td>{d[-1]:.1f}</td>"
                        f"<td>{', '.join(f'{v:.1f}' for v in d[pk])}</td></tr>")
        ax.set_xlabel('distance along profile (µm)', fontsize=8)
        ax.set_ylabel(f'RFP ({self.norm_tb.value})', fontsize=8)
        ax.tick_params(labelsize=7)
        if rows:
            ax.legend(fontsize=7, loc='upper right')
        else:
            ax.text(0.5, 0.5, 'click on the image to draw a profile (double-click to finish)', ha='center',
                    va='center', transform=ax.transAxes, color='gray')
        self.landmarks.value = ('<table><tr><th>profile</th><th>length (µm)</th><th>landmarks: peak positions (µm)</th></tr>'
                                + ''.join(rows) + '</table>') if rows else ''
        self.pfig.tight_layout()
        self.pfig.canvas.draw_idle()

    # -- interaction --
    def on_click(self, ev):
        if _toolbar_busy(self.fig) or ev.inaxes is not self.ax or ev.xdata is None:
            return
        if ev.button == 3:
            self.undo_point()
        elif ev.button == 1 and ev.dblclick:
            self.finish()
        elif ev.button == 1:
            self.pending.append(self.to_um(ev.ydata, ev.xdata))
            self.refresh()

    def add_profile(self, pts_um, name=None, view=None, width_um=None):
        """Add a profile programmatically: ``pts_um`` = [(row_um, col_um), ...] in the axes of ``view``."""
        i = len(self.profiles)
        view = view or self.view_tb.value
        self.profiles.append({'name': name or f'P{i + 1}', 'view': view, 'axes': PROFILE_VIEWS[view],
                              'z_drawn': int(self.z_sl.value), 'pts_um': [list(map(float, q)) for q in pts_um],
                              'width_um': float(width_um or self.width.value), 'color': self.colors[i % 10]})
        self.refresh()

    def finish(self):
        pts = [q for i, q in enumerate(self.pending) if i == 0 or q != self.pending[i - 1]]
        self.pending = []
        if len(pts) >= 2:
            self.add_profile(pts)
        else:
            self.refresh()

    def undo_point(self):
        if self.pending:
            self.pending.pop()
        self.refresh()

    def delete_last(self):
        if self.profiles:
            self.profiles.pop()
        self.refresh()

    def clear(self):
        self.profiles, self.pending = [], []
        self.refresh()

    def save(self, path: Optional[str] = None):
        path = path or self.path.value
        os.makedirs(os.path.dirname(path), exist_ok=True)
        out = {'dataset': os.path.basename(self.S.out_dir), 'tag': self.S.tag, 'source': self.src_dd.value,
               'units': 'µm: xy = native pixel × 0.36, z = plane × 1.08', 'profiles': []}
        for p in self.profiles:
            q = {k: v for k, v in p.items() if k != 'color'}
            q['axes'] = list(p['axes'])
            out['profiles'].append(q)
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
        self._msg(f'saved {len(self.profiles)} profile(s) to {path}')

    def load(self, path: Optional[str] = None):
        path = path or self.path.value
        with open(path) as f:
            d = json.load(f)
        self.profiles = []
        for i, q in enumerate(d.get('profiles', [])):
            q['color'] = self.colors[i % 10]
            q['axes'] = tuple(q.get('axes', PROFILE_VIEWS[q['view']]))
            self.profiles.append(q)
        self.refresh()
        self._msg(f"loaded {len(self.profiles)} profile(s) from {path} (drawn on {d.get('dataset')})")

    def profile_table(self) -> pd.DataFrame:
        """Long table of every profile in the current view sampled on the current image."""
        img = self.image()
        out = []
        for p in self.visible():
            d, y = self.sample(p, img)
            out.append(pd.DataFrame({'profile': p['name'], 'distance_um': d, 'value': y}))
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['profile', 'distance_um', 'value'])

    def stability(self, idx: int = -1):
        """Resample profile ``idx`` (in the current view) on every ``stride``-th frame of the binned extract (if that
        is the source) or of the native registered frames (otherwise), plot the T × distance kymograph and the
        per-frame Pearson r with the time-mean profile."""
        vis = self.visible()
        if not vis:
            self._msg('no profile in this view')
            return None
        p = vis[idx]
        S = self.S
        frames = np.arange(0, S.T, int(self.stride.value))
        binned = self.binned or S.raw is None
        rows, d = [], None
        stack = self.binned_stack(self.view_tb.value) if binned else None
        for j, t in enumerate(frames):
            if not binned and j % 10 == 0:
                self._msg(f'stability: frame {t} ({j + 1}/{len(frames)}) …')
            img = stack[t] if binned else self._project(np.asarray(S.raw[int(t), 1], np.float32), self.view_tb.value)
            dd, v = self._sample_with(p, img, binned)
            d = dd if d is None else d
            rows.append(v)
        n = min(len(r) for r in rows)
        K = np.array([r[:n] for r in rows])
        ok = S.frame_ok[frames]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean = np.nanmean(K[ok], axis=0)
        r = np.array([nan_corr(k, mean) for k in K])
        a0, a1 = self.sax
        for a in self.sax:
            a.clear(); a.set_axis_on()
        lo, hi = _pct_limits(K, 1, 99)
        a0.imshow(K.T, aspect='auto', cmap='magma', vmin=lo, vmax=hi, interpolation='nearest',
                  extent=[S.t_s[frames[0]], S.t_s[frames[-1]], d[n - 1], d[0]])
        a0.set_ylabel(f"{p['name']}: distance (µm)", fontsize=8)
        a0.set_title(f"{p['name']} across frames ({'binned extract' if binned else 'native registered'}, "
                     f"every {self.stride.value}th frame): median r with the mean profile = "
                     f"{np.nanmedian(r[ok]):.3f} (good frames), 10th pct {np.nanpercentile(r[ok], 10):.3f}", fontsize=9)
        a1.plot(S.t_s[frames], r, lw=0.8, color=p['color'])
        a1.fill_between(S.t_s[frames], 0, 1, where=~ok, transform=a1.get_xaxis_transform(), color='k', alpha=0.1, lw=0)
        _mark_encounter(a1, S)
        a1.set_xlim(a0.get_xlim())
        a1.set_ylabel('r with mean', fontsize=8); a1.set_xlabel('time (s)', fontsize=8)
        for a in self.sax:
            a.tick_params(labelsize=7)
        self.sfig.tight_layout()
        self.sfig.canvas.draw_idle()
        self.refresh()
        return pd.DataFrame({'frame': frames, 't_s': S.t_s[frames], 'r_with_mean': r, 'frame_ok': ok})

    def _sample_with(self, p, img, binned):
        """Sample ``p`` on ``img`` whose geometry is binned (``binned``) or native, whatever the current source."""
        ra, ca = self.axes_rc

        def cal(a):
            if a == 'z':
                return Z_UM, 0.0
            return (PIX_UM * self.S.bin_hw, PIX_UM * (self.S.bin_hw - 1) / 2.0) if binned else (PIX_UM, 0.0)
        (rs, ro), (cs, co) = cal(ra), cal(ca)
        P = np.asarray(p['pts_um'], float)
        px = np.c_[(P[:, 0] - ro) / rs, (P[:, 1] - co) / cs]
        return sample_profile(img, px, self.width.value / min(rs, cs), rs, cs)

    def widget(self):
        import ipywidgets as W
        b = self.btns
        return W.VBox([
            W.HBox([self.src_dd, self.view_tb, self.stat_tb, self.z_sl]),
            self.fc.box(),
            W.HBox([self.lo, self.hi, self.auto_btn, self.gamma, self.cmap_dd, self.flipx, self.flipy]),
            W.HBox([self.width, self.norm_tb, self.prom, b['finish'], b['undo point'], b['delete last'], b['clear']]),
            W.HBox([self.path, b['save'], b['load'], self.stride, b['stability over time']]),
            self.info, self.fig.canvas, self.pfig.canvas, self.landmarks, self.sfig.canvas])


def _hex(c):
    from matplotlib.colors import to_hex
    return to_hex(c)


def rfp_profile_tool(S: Session, z: Optional[int] = None, source: str = PROFILE_SOURCES[0], view: str = 'z-MIP'):
    """Display an :class:`RfpProfileTool` and return it (``.profiles``, ``.profile_table()``, ``.stability()``,
    ``.save()`` / ``.load()``, ``.add_profile(pts_um, view=...)``)."""
    from IPython.display import display
    tool = RfpProfileTool(S, z=z, source=source, view=view)
    display(tool.widget())
    return tool
