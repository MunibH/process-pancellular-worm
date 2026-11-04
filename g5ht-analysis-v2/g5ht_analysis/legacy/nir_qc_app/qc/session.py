# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/qc/session.py
# Verbatim legacy code; reads processed stages .npz + nir h5 (Dash QC app). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""State + data access for the QC app. No GUI code here (unit-testable).

Holds: pipeline stages (T,Z,H,W) or (Z,H,W), their three MIPs, cached colour
limits, picked voxels/ROIs and their traces, the NIR behaviour movie (lazy,
thread-safe), the NIR<->confocal frame mapping, and the 'encounter' label.
"""
from __future__ import annotations

import csv
import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import h5py
import numpy as np

from . import render as R

VIEWS = ("z", "y", "x")
VIEW_LABEL = {"z": "Z-MIP  (x–y)", "y": "Y-MIP  (x–z)", "x": "X-MIP  (y–z)"}
_COLLAPSE = {"z": 1, "y": 2, "x": 3}          # axis of a (T,Z,H,W) array
VIEW_AXES = {"z": ("y", "x"), "y": ("z", "x"), "x": ("z", "y")}   # (rows, cols)


# ───────────────────────── NIR movie (lazy, cached, locked) ─────────────────
class NirVideo:
    """Random-access reader for `img_nir` that keeps the file open and caches
    recently used frames. h5py is not thread-safe and Dash serves callbacks
    from a thread pool, hence the lock."""

    def __init__(self, h5_path, dataset="img_nir", frame_axis="auto",
                 cache_size=192, downsample=1):
        self.path = h5_path
        self._lock = threading.Lock()
        self._f = h5py.File(h5_path, "r")
        self._d = self._f[dataset]
        shp = self._d.shape
        if frame_axis == "auto":
            frame_axis = 0 if shp[0] >= max(shp[1:]) else int(np.argmax(shp))
        self.frame_axis = int(frame_axis)
        self.n_frames = int(shp[self.frame_axis])
        self.downsample = max(1, int(downsample))
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._cache_size = int(cache_size)
        self._clim = None

    def frame(self, i: int) -> np.ndarray:
        i = int(np.clip(i, 0, self.n_frames - 1))
        hit = self._cache.get(i)
        if hit is not None:
            self._cache.move_to_end(i)
            return hit
        sl = [slice(None)] * self._d.ndim
        sl[self.frame_axis] = i
        with self._lock:
            img = np.asarray(self._d[tuple(sl)])
        if self.downsample > 1:
            img = img[::self.downsample, ::self.downsample]
        self._cache[i] = img
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return img

    @property
    def clim(self):
        if self._clim is None:
            self._clim = R.robust_clim(self.frame(self.n_frames // 2), 1, 99.5)
        return self._clim

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


# ───────────────────────────────── picks ───────────────────────────────────
@dataclass
class Pick:
    name: str
    kind: str                      # 'voxel' | 'roi'
    stage: str
    color: str
    trace: np.ndarray
    zyx: Optional[tuple] = None    # voxel picks
    view: Optional[str] = None     # ROI picks: which MIP it was drawn on
    verts: Optional[list] = None
    mask_shape: Optional[tuple] = None
    mask: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class Encounter:
    """Frame at which the worm encounters food, in both clocks."""
    nir_index: int            # index into rez arrays / behaviour traces
    nir_frame_raw: int        # frame number inside img_nir (rez['frame_indices'])
    confocal_volume: int      # confocal volume index
    nir_time_s: float
    confocal_time_s: float
    source: str = "manual"    # which clock the user clicked in
    note: str = ""
    labeled_at: str = ""

    def to_dict(self):
        d = dict(self.__dict__)
        d["labeled_at"] = self.labeled_at or datetime.now().isoformat(timespec="seconds")
        return d


_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
           "#f032e6", "#bcf60c", "#fabebe", "#008080"]


# ───────────────────────────────── session ─────────────────────────────────
class QCSession:
    def __init__(self, stages: dict, fps: float = 1.0, valid_mask=None, bad_tz=None,
                 behavior=None, nir: Optional[NirVideo] = None, out_dir=None,
                 voxel_size=(1.0, 1.0, 1.0), name="recording", reduce="max",
                 as_float32=True):
        if not stages:
            raise ValueError("stages must be a non-empty dict name -> array")
        self.stages = {k: (np.asarray(v, dtype=np.float32) if as_float32 and
                           np.asarray(v).dtype not in (np.float32,) else np.asarray(v))
                       for k, v in stages.items()}
        self.fps = float(fps)
        self.valid_mask = None if valid_mask is None else np.asarray(valid_mask).astype(bool)
        self.bad_tz = None if bad_tz is None else np.asarray(bad_tz).astype(bool)
        self.behavior = behavior                 # aggregate.BehaviorData or None
        self.nir = nir
        self.out_dir = out_dir or os.getcwd()
        self.dz, self.dy, self.dx = map(float, voxel_size)
        self.name = name
        self.reduce = reduce

        ref = next(iter(self.stages.values()))
        self.Z = ref.shape[1] if ref.ndim == 4 else ref.shape[0]
        self.H, self.W = ref.shape[-2:]
        for k, v in self.stages.items():
            if v.shape[-2:] != (self.H, self.W):
                raise ValueError(f"stage {k!r} has grid {v.shape[-2:]}, expected {(self.H, self.W)}")

        self._mip: dict = {}
        self._clim: dict = {}
        self._lock = threading.Lock()
        self.picks: list[Pick] = []
        self.encounter: Optional[Encounter] = None
        self.nir_offset = 0                      # manual NIR/confocal nudge (frames)
        self._n_named = 0

    # ---- geometry ---------------------------------------------------------
    def is_4d(self, stage):  return self.stages[stage].ndim == 4
    def t_len(self, stage):  return int(self.stages[stage].shape[0]) if self.is_4d(stage) else 1
    @property
    def n_volumes(self):     return max(self.t_len(s) for s in self.stages)

    def view_shape(self, view):
        return {"z": (self.H, self.W), "y": (self.Z, self.W), "x": (self.Z, self.H)}[view]

    def view_aspect(self, view):
        """Physical row/col size ratio -> plotly yaxis.scaleratio."""
        return {"z": self.dy / self.dx, "y": self.dz / self.dx, "x": self.dz / self.dy}[view]

    # ---- MIPs (computed once, cached) ------------------------------------
    def mip(self, stage, view, reduce=None):
        reduce = reduce or self.reduce
        key = (stage, view, reduce)
        with self._lock:
            if key in self._mip:
                return self._mip[key]
        arr = self.stages[stage]
        ax = _COLLAPSE[view] if arr.ndim == 4 else _COLLAPSE[view] - 1
        fn = np.nanmax if reduce == "max" else (np.nanmean if reduce == "mean" else np.nanmin)
        if arr.ndim == 4:                       # chunk over t to bound memory
            out = np.empty(np.delete(arr.shape, ax), dtype=np.float32)
            step = max(1, int(3e7 // max(arr[0].size, 1)))
            for i in range(0, arr.shape[0], step):
                out[i:i + step] = fn(arr[i:i + step], axis=ax)
        else:
            out = fn(arr, axis=ax).astype(np.float32)
        with self._lock:
            self._mip[key] = out
        return out

    def precompute(self, background=True):
        """Warm the MIP + clim caches so the first interaction is instant."""
        def work():
            for s in self.stages:
                for v in VIEWS:
                    self.mip(s, v); self.auto_clim(s, v)
        if background:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()

    def frame_image(self, stage, view, t, reduce=None):
        m = self.mip(stage, view, reduce)
        if self.is_4d(stage):
            return m[int(np.clip(t, 0, m.shape[0] - 1))]
        return m

    def mask_overlay(self, view):
        if self.valid_mask is None:
            return None
        ax = _COLLAPSE[view] - 1
        return np.nanmax(self.valid_mask.astype(np.float32), axis=ax) > 0.5

    def auto_clim(self, stage, view, lo=2.0, hi=99.5, reduce=None):
        key = (stage, view, lo, hi, reduce or self.reduce)
        if key not in self._clim:
            self._clim[key] = R.robust_clim(self.mip(stage, view, reduce), lo, hi)
        return self._clim[key]

    # ---- traces ----------------------------------------------------------
    def best_z(self, stage, t, y, x):
        """Brightest Z at (y,x) — used so a click on the Z-MIP lands on a real voxel."""
        a = self.stages[stage]
        col = a[int(t), :, int(y), int(x)] if a.ndim == 4 else a[:, int(y), int(x)]
        return int(np.nanargmax(col)) if np.isfinite(col).any() else self.Z // 2

    def voxel_trace(self, stage, z, y, x):
        a = self.stages[stage]
        if a.ndim != 4:
            return np.full(1, float(a[z, y, x]))
        return np.asarray(a[:, int(z), int(y), int(x)], dtype=float)

    def mip_trace(self, stage, view, row, col, reduce=None):
        m = self.mip(stage, view, reduce)
        return np.asarray(m[:, int(row), int(col)], dtype=float) if self.is_4d(stage) \
            else np.full(1, float(m[row, col]))

    def roi_trace(self, stage, view, mask, reduce=None):
        m = self.mip(stage, view, reduce)
        if not self.is_4d(stage):
            return np.full(1, float(np.nanmean(m[mask])))
        return np.nanmean(m[:, mask], axis=1)

    def zt_matrix(self, stage, y, x):
        """(Z,T) for the z-t heatmap of a picked column."""
        a = self.stages[stage]
        return np.asarray(a[:, :, int(y), int(x)], dtype=float).T if a.ndim == 4 else None

    # ---- picking ---------------------------------------------------------
    def _name(self, kind, name=None):
        self._n_named += 1
        return name or f"{kind}{self._n_named}"

    def add_voxel(self, stage, z, y, x, name=None):
        p = Pick(self._name("v", name), "voxel", stage, _COLORS[len(self.picks) % len(_COLORS)],
                 self.voxel_trace(stage, z, y, x), zyx=(int(z), int(y), int(x)))
        self.picks.append(p)
        return p

    def add_roi(self, stage, view, mask, verts, name=None):
        p = Pick(self._name("roi", name), "roi", stage, _COLORS[len(self.picks) % len(_COLORS)],
                 self.roi_trace(stage, view, mask), view=view, verts=verts,
                 mask_shape=mask.shape, mask=mask)
        self.picks.append(p)
        return p

    def clear_picks(self):
        self.picks = []
        self._n_named = 0

    def undo_pick(self):
        if self.picks:
            self.picks.pop()

    # ---- clocks / sync ---------------------------------------------------
    @property
    def confocal_time(self):
        if self.behavior is not None and self.behavior.confocal_time is not None:
            return np.asarray(self.behavior.confocal_time, float)
        return np.arange(self.n_volumes) / max(self.fps, 1e-9)

    @property
    def nir_time(self):
        return None if self.behavior is None else np.asarray(self.behavior.nir_time, float)

    def nir_index_for_volume(self, v: int) -> Optional[int]:
        """Middle NIR frame of confocal volume v (analysis index, not raw frame)."""
        b = self.behavior
        if b is None:
            return None
        idx = b.sync["confocal_to_nir"]
        v = int(np.clip(v, 0, len(idx) - 1))
        ii = np.asarray(idx[v], int)
        if ii.size:
            return int(ii[ii.size // 2])
        # fall back to nearest time
        ct, nt = self.confocal_time, self.nir_time
        if nt is None or not np.isfinite(ct[v]):
            return None
        return int(np.nanargmin(np.abs(nt - ct[v])))

    def volume_for_nir_index(self, i: int) -> Optional[int]:
        b = self.behavior
        if b is None:
            return None
        n2c = np.asarray(b.sync["nir_to_confocal"])
        if 0 <= i < n2c.size and np.isfinite(n2c[i]):
            return int(n2c[i])
        ct = self.confocal_time
        nt = self.nir_time
        return int(np.nanargmin(np.abs(ct - nt[i]))) if nt is not None else None

    def raw_nir_frame(self, nir_index: int) -> int:
        """Map analysis index -> frame number in img_nir (+ manual offset)."""
        fi = None if self.behavior is None else np.asarray(self.behavior.rez["frame_indices"], int)
        raw = int(fi[nir_index]) if (fi is not None and 0 <= nir_index < fi.size) else int(nir_index)
        return raw + int(self.nir_offset)

    # ---- encounter -------------------------------------------------------
    def set_encounter(self, *, volume=None, nir_index=None, note="", source="manual"):
        if volume is None and nir_index is None:
            raise ValueError("give volume= or nir_index=")
        if nir_index is None:
            nir_index = self.nir_index_for_volume(volume)
        if volume is None:
            volume = self.volume_for_nir_index(nir_index)
        nt, ct = self.nir_time, self.confocal_time
        self.encounter = Encounter(
            nir_index=int(nir_index) if nir_index is not None else -1,
            nir_frame_raw=self.raw_nir_frame(nir_index) if nir_index is not None else -1,
            confocal_volume=int(volume) if volume is not None else -1,
            nir_time_s=float(nt[nir_index]) if (nt is not None and nir_index is not None) else float("nan"),
            confocal_time_s=float(ct[volume]) if volume is not None else float("nan"),
            source=source, note=note,
            labeled_at=datetime.now().isoformat(timespec="seconds"))
        return self.encounter

    def save_encounter(self, path=None):
        if self.encounter is None:
            raise RuntimeError("no encounter labelled yet")
        out = path or os.path.join(self.out_dir, "qc", "encounter.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        payload = {"dataset": self.name,
                   "n_confocal_volumes": int(self.n_volumes),
                   "n_nir_frames": int(self.nir.n_frames) if self.nir else None,
                   "nir_offset_applied": int(self.nir_offset),
                   **self.encounter.to_dict()}
        with open(out, "w") as f:
            json.dump(payload, f, indent=2)
        return out

    # ---- session / export ------------------------------------------------
    def save_session(self, path=None):
        out = path or os.path.join(self.out_dir, "qc", "qc_session.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        payload = {
            "dataset": self.name, "saved_at": datetime.now().isoformat(timespec="seconds"),
            "encounter": self.encounter.to_dict() if self.encounter else None,
            "nir_offset": int(self.nir_offset),
            "picks": [{"name": p.name, "kind": p.kind, "stage": p.stage, "zyx": p.zyx,
                       "view": p.view, "verts": p.verts,
                       "trace": np.asarray(p.trace, float).tolist()} for p in self.picks],
        }
        with open(out, "w") as f:
            json.dump(payload, f, indent=2)
        return out

    def export_traces_csv(self, path=None):
        """Export picked traces + metadata (coordinates for voxels/ROIs in z-MIP space).
        
        Format:
            - Metadata header: each pick on its own row with kind, stage, coords
            - Blank line
            - Data table: time, confocal_time, then one column per pick
        """
        out = path or os.path.join(self.out_dir, "qc", "qc_traces.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        
        n = max((len(p.trace) for p in self.picks), default=0)
        ct = self.confocal_time
        
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            
            # ─── Metadata header ─────────────────────────────────────────
            w.writerow(["# QC picks export", self.name, 
                       f"exported {datetime.now().isoformat(timespec='seconds')}"])
            w.writerow(["# pick_name", "kind", "stage", "z_mip_y", "z_mip_x", "num_frames"])
            for p in self.picks:
                if p.kind == "voxel":
                    y, x = p.zyx[1], p.zyx[2]
                    coords = f"{y},{x}"
                else:  # roi
                    centroid_y = np.mean([v[1] for v in p.verts])
                    centroid_x = np.mean([v[0] for v in p.verts])
                    coords = f"{centroid_y:.1f},{centroid_x:.1f}"
                w.writerow([p.name, p.kind, p.stage, coords.split(",")[0], coords.split(",")[1], len(p.trace)])
            
            # ─── Blank separator ─────────────────────────────────────────
            w.writerow([])
            
            # ─── Data table ──────────────────────────────────────────────
            w.writerow(["t_volume", "time_s"] + [p.name for p in self.picks])
            for i in range(n):
                row = [i, ct[i] if i < len(ct) else np.nan]
                for p in self.picks:
                    tr = p.trace[i] if i < len(p.trace) else np.nan
                    row.append(tr)
                w.writerow(row)
        
        return out


# ───────────────────── convenience constructors ───────────────────────────
def session_from_proc(proc, nir_h5=None, behavior=None, out_dir=None,
                      voxel_size=(1.0, 1.0, 1.0), name="recording", nir_downsample=2):
    """Same stage dict as the old launch_explorer(), plus NIR + behaviour."""
    stages = {"dRR0_filtered": proc.dRR0_filtered, "dRR0": proc.dRR0, "ratio": proc.ratio}
    for key in ("rfp_ref", "snr_map", "reliability_map", "valid_mask", "valid_mask_pre_snr"):
        val = getattr(proc, key, None)
        if val is not None:
            stages[key] = val.astype(np.float32)
    nir = NirVideo(nir_h5, downsample=nir_downsample) if nir_h5 else None
    s = QCSession(stages, fps=proc.cfg.fps, valid_mask=proc.valid_mask,
                  bad_tz=getattr(proc, "bad_tz", None), behavior=behavior, nir=nir,
                  out_dir=out_dir, voxel_size=voxel_size, name=name)
    s.precompute()
    return s