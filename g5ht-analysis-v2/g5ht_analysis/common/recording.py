"""One preprocessed recording (was ``validation_utils.Session``): lazy zarr handles, a per-plane LRU cache,
projections, behaviour traces and ROIs.

Everything is loaded lazily from ``<OUT_DIR>/preprocess[_<tag>]/{extract,preprocessed}.zarr`` (through
``g5ht_processing.preproc``) and the registered source zarr. The 4-D arrays are chunked (T, 1, H, W), so one
z-plane of one array is a single chunk: the viewers work plane by plane and cache planes (LRU). The h-/w-/z-
projections need every plane once; they are computed in one streaming pass per signal and cached ON THE DATA in
``preprocess[_tag]/qc/validation_cache/proj_<kind>.npz`` (a documented side effect: the cache lives next to the
dataset so every analysis shares it).

    R = Recording(nd2_or_dir)              # or Recording(nd2, tag='elastix'); Session is an alias
    tr = R.traces()                        # per-volume behaviour + global-signal table (t_s, velocity, reversal, ...)
    P = R.projections('dRR0_filtered')     # {(stat, masked, axis): array}
    R.rois, R.roi_traces(), R.voxel_traces(z, y, x), R.exclusion_table()

Behaviour columns come from the ``beh_*`` arrays of preprocessed.zarr; ``reversal`` is ``beh_reversal`` (the NIR
v2 reversal mask aggregated per volume) when present, else the NIR files, else ``velocity < 0``
(``rev_source`` says which); ``pumping`` (Hz) is counted from ``nir/pumps.csv`` when it exists, else
``beh_pumping`` (``pump_source`` says which).
"""
from __future__ import annotations

import json
import os
import warnings
from collections import OrderedDict
from typing import Optional

import numpy as np
import pandas as pd

from g5ht_processing.preproc import io
from g5ht_processing.preproc.params import BAD_SAMPLE, EXCL, FRAME_BAD  # noqa: F401  (re-exported for the viewers)
from g5ht_processing.preproc.temporal import highpass, nan_corr  # noqa: F401

from .signals import pct_limits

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
class Recording:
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
        self.name = os.path.basename(os.path.normpath(self.out_dir))   # = g5ht_processing Dataset.name (file names, titles)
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
    def _fit_T(self, x) -> np.ndarray:
        """A per-volume trace padded with NaN / trimmed to T."""
        x = np.asarray(x, float).ravel()[:self.T]
        return np.concatenate([x, np.full(self.T - x.size, np.nan)])

    def _behavior(self):
        """The NIR behaviour of this dataset (``g5ht_processing.nir.aggregate.load_behavior`` via
        ``load_behavior_safe``: nir_rez.h5 + sync_results.h5 + nir/pumps.csv), loaded once; None if unavailable."""
        if not hasattr(self, '_beh'):
            self._beh = None
            try:
                from g5ht_processing.preproc.context import load_behavior_safe
                self._beh = load_behavior_safe(self.out_dir, verbose=False)
            except Exception as e:  # noqa: BLE001
                print(f'[behavior] NIR behaviour unavailable ({type(e).__name__}: {e})')
        return self._beh

    def pumping(self) -> np.ndarray:
        """Per-volume pumping rate (Hz): onsets of the hand-labelled ``nir/pumps.csv`` (ms from the start of the NIR
        recording) counted in a centred 2 s window at each volume time (``pumping_rate_at`` on the confocal clock;
        0 in pauses, NaN outside the annotated span). Read fresh from the csv when it exists, so newly annotated
        datasets need no re-preprocessing; else ``beh_pumping`` of preprocessed.zarr; else NaN. ``pump_source``
        says which."""
        if getattr(self, '_pump', None) is None:
            pump, self.pump_source = None, 'none'
            if os.path.exists(os.path.join(self.out_dir, 'nir', 'pumps.csv')):
                b = self._behavior()
                if b is not None and getattr(b, 'pumping_rate_confocal', None) is not None:
                    pump, self.pump_source = self._fit_T(b.pumping_rate_confocal), 'nir/pumps.csv'
            if pump is None and self.pp.has('beh_pumping'):
                p = self._fit_T(self.pp.beh_pumping)
                if np.isfinite(p).any():
                    pump, self.pump_source = p, 'beh_pumping (preprocessed.zarr)'
            self._pump = pump if pump is not None else np.full(self.T, np.nan)
        return self._pump

    def reversals(self) -> np.ndarray:
        """Per-volume reversal fraction: ``beh_reversal`` of preprocessed.zarr (the NIR v2 reversal mask aggregated
        to the confocal clock) when stored; else the NIR files (``reversals_confocal``); else ``velocity < 0``.
        ``rev_source`` says which."""
        if self._rev is None:
            rev = None
            if self.pp.has('beh_reversal'):
                r = np.asarray(self.pp.beh_reversal, float).ravel()[:self.T]
                rev = np.concatenate([r, np.full(self.T - r.size, np.nan)])
                self.rev_source = 'beh_reversal (preprocessed.zarr)'
            if rev is None:
                b = self._behavior()
                if b is not None and getattr(b, 'reversals_confocal', None) is not None:
                    rev = self._fit_T(b.reversals_confocal)
                    self.rev_source = 'NIR reversal_mask'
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
        for k in ('beh_speed', 'beh_velocity', 'beh_posture_head_curv', 'beh_posture_body_curv',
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
        d['pumping'] = self.pumping()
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
            from g5ht_processing.preproc.access import roi_masks
            m, _, _ = roi_masks(self.out_dir, (self.Z, self.H, self.W), self.bin_hw)
            self._rois = dict(m)
            if self.pp.has('null_mask'):
                self._rois['null_region'] = np.asarray(self.pp.null_mask, bool)
        return self._rois

    def roi_traces(self, signal: str = 'dRR0_filtered') -> pd.DataFrame:
        from g5ht_processing.preproc.access import roi_traces
        return roi_traces(self.pp, self.rois, signal=signal)

    def exclusion_table(self) -> pd.DataFrame:
        er = np.asarray(self.pp.exclude_reason).astype(int)
        tissue = (er & EXCL['outside_tissue']) == 0
        rows = [{'reason': k, 'bit': int(np.log2(b)), 'n_voxels': int(((er & b) > 0).sum()),
                 'pct_of_tissue': 100 * float(((er & b) > 0)[tissue].mean())} for k, b in EXCL.items()]
        rows.append({'reason': 'VALID', 'bit': -1, 'n_voxels': int(self.valid.sum()),
                     'pct_of_tissue': 100 * float(self.valid[tissue].mean())})
        return pd.DataFrame(rows)


Session = Recording          # the old name


def _pct_limits(x, lo=1, hi=99, sym=False):
    """= common.signals.pct_limits (kept under the old name for the viewers)."""
    with np.errstate(all='ignore'):
        return pct_limits(np.asarray(x, float), lo, hi, sym)
