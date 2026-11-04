"""Behaviour on the confocal volume clock: ``load_behavior`` -> :class:`BehaviorData`.

NIR-rate metrics are averaged over the NIR frames of each volume (``sync['confocal_to_nir']``).
Velocity on the volume clock is computed from the per-volume mean body positions with the same
``locomotion.signed_velocity`` (k = 2 volumes ~ +-1 s), matching the convention in
``working_with_g5ht_data.ipynb``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter

from . import locomotion as loco
from .params import Params
from .rez import load_rez_h5
from .sync import load_sync_h5


def temporal_lowpass_2d(vol_tf, fps, cutoff_hz, order, causal=True):
    """Butterworth low-pass along axis 0 of (T, N); columns with any NaN stay NaN."""
    out = np.full_like(vol_tf, np.nan)
    ok = np.all(np.isfinite(vol_tf), axis=0)
    b, a = butter(order, cutoff_hz / (fps / 2), btype="low")
    out[:, ok] = (lfilter if causal else filtfilt)(b, a, vol_tf[:, ok], axis=0)
    return out


def _circ_mean(a, axis=0):
    a = np.asarray(a, float)
    return np.arctan2(np.nansum(np.sin(a), axis=axis), np.nansum(np.cos(a), axis=axis))


def aggregate_to_confocal(values, confocal_to_nir, circular=False):
    """Average a per-NIR-frame metric over the NIR frames of each confocal volume (NaN if none)."""
    values = np.asarray(values, float)
    n_conf = len(confocal_to_nir)
    out = np.full((n_conf,) + values.shape[1:], np.nan)
    for i, idx in enumerate(confocal_to_nir):
        idx = np.asarray(idx, dtype=int)
        idx = idx[(idx >= 0) & (idx < len(values))]
        if idx.size == 0:
            continue
        vals = values[idx]
        if not np.isfinite(vals).any():
            continue
        with np.errstate(invalid="ignore"):
            out[i] = _circ_mean(vals, axis=0) if circular else np.nanmean(vals, axis=0)
    return out


PUMP_WINDOW_S = 2.0   # width of the centred counting window of the pumping rate


def load_pump_onsets(pumps_path) -> np.ndarray:
    """Pump onsets (s, sorted) from a hand-labelled ``pumps.csv`` (column ``pumps.onset`` in ms from the start
    of the NIR recording, i.e. the same clock as ``nir_time``)."""
    df = pd.read_csv(pumps_path)
    t = pd.to_numeric(df["pumps.onset"], errors="coerce").to_numpy(float) / 1000.0
    return np.sort(t[np.isfinite(t)])


def pumping_rate_at(onsets_s, t, window_s: float = PUMP_WINDOW_S) -> np.ndarray:
    """Pumping rate (Hz) at each time ``t``: number of onsets in ``[t - w/2, t + w/2)`` divided by ``w``.

    Stretches without pumps inside the annotated span read 0; times outside ``[first onset, last onset]`` (not
    annotated) and NaN times are NaN. ``onsets_s`` must share the clock of ``t`` (NIR recording seconds)."""
    on = np.sort(np.asarray(onsets_s, float).ravel())
    on = on[np.isfinite(on)]
    t = np.asarray(t, float)
    out = np.full(t.shape, np.nan)
    if on.size < 2:
        return out
    ok = np.isfinite(t) & (t >= on[0]) & (t <= on[-1])
    h = 0.5 * window_s
    n = np.searchsorted(on, t[ok] + h, side="left") - np.searchsorted(on, t[ok] - h, side="left")
    out[ok] = n / window_s
    return out


def sync_pumping_to_confocal(pumping_rate, pumping_times, confocal_time, max_gap=None):
    """Interpolate a pumping-rate trace (own timestamps, s) onto the confocal clock (legacy; ``load_behavior``
    now counts onsets directly on each clock with ``pumping_rate_at``)."""
    r = np.asarray(pumping_rate, float).ravel()
    t = np.asarray(pumping_times, float).ravel()
    ct = np.asarray(confocal_time, float).ravel()
    order = np.argsort(t)
    t, r = t[order], r[order]
    good = np.isfinite(r) & np.isfinite(t)
    t, r = t[good], r[good]
    out = np.full(ct.shape, np.nan)
    ok = np.isfinite(ct)
    if t.size >= 2:
        out[ok] = np.interp(ct[ok], t, r, left=np.nan, right=np.nan)
        if max_gap is not None:
            idx = np.clip(np.searchsorted(t, ct[ok]), 1, len(t) - 1)
            gap = np.minimum(np.abs(ct[ok] - t[idx - 1]), np.abs(ct[ok] - t[idx]))
            tmp = out[ok]
            tmp[gap > max_gap] = np.nan
            out[ok] = tmp
    return out


@dataclass
class BehaviorData:
    """NIR behaviour synced to the confocal-volume clock (see ``load_behavior``)."""

    rez: dict
    sync: dict
    params: Params
    nir_time: np.ndarray               # (n_nir,) s
    confocal_time: np.ndarray          # (n_vol,) s, NaN for volumes without NIR frames
    velocity_nir: np.ndarray           # (n_nir,) mm/s, signed
    velocity_confocal: np.ndarray      # (n_vol,) mm/s from per-volume positions (k = 2)
    speed_nir: np.ndarray
    speed_confocal: np.ndarray
    reversals_nir: np.ndarray          # (n_nir,) bool
    reversals_confocal: np.ndarray     # (n_vol,) fraction of the volume's NIR frames reversing
    positions_confocal: dict           # part -> (n_vol, 2) mm
    angle_matrix_confocal: np.ndarray
    pumping_times: np.ndarray | None
    pumping_rate_nir: np.ndarray | None
    pumping_rate_confocal: np.ndarray | None
    metrics_nir: dict = field(default_factory=dict)
    metrics_confocal: dict = field(default_factory=dict)
    locomotion_recomputed: bool = False  # True when the file was format 1 and locomotion was redone here

    # aliases used by the preprocessing stage
    @property
    def reversal_confocal(self):
        return self.reversals_confocal

    def nir_index_to_volume(self, i):
        n2c = np.asarray(self.sync["nir_to_confocal"])
        return int(n2c[i]) if 0 <= i < n2c.size and np.isfinite(n2c[i]) else None

    def volume_to_nir_index(self, v, how="middle"):
        ii = np.asarray(self.sync["confocal_to_nir"][int(v)], int)
        if ii.size == 0:
            return None
        return int(ii[0] if how == "first" else ii[-1] if how == "last" else ii[ii.size // 2])

    def raw_nir_frame(self, i):
        return int(np.asarray(self.rez["frame_indices"], int)[i])

    def to_confocal(self, values, circular=False):
        return aggregate_to_confocal(values, self.sync["confocal_to_nir"], circular=circular)

    def trace(self, name, clock="confocal"):
        return (self.metrics_confocal if clock == "confocal" else self.metrics_nir).get(name)

    def panels(self, names=("velocity", "speed", "reversal", "angular_velocity", "body_curvature", "head_curvature")):
        return [(n, self.confocal_time, np.asarray(self.metrics_confocal[n], float))
                for n in names if n in self.metrics_confocal and np.ndim(self.metrics_confocal[n]) == 1]


def _collect_metrics(rez, groups=("locomotion", "posture", "confocal")):
    metrics = {}
    for g in groups:
        for k, v in (rez.get(g) or {}).items():
            if isinstance(v, (str, bytes)) or np.ndim(v) == 0:
                continue
            v = np.asarray(v)
            if v.ndim in (1, 2) and v.shape[0] > 1:
                metrics[k if k not in metrics else f"{g}.{k}"] = v.astype(float)
    return metrics


def load_behavior(rez_path, sync_path, params_path=None, pumps_path=None, load_seg=False,
                  load_skeleton=False, load_per_frame=False, half_window_s=None) -> BehaviorData:
    """Load ``nir_rez.h5`` + ``sync_results.h5`` (+ params, + hand-labelled ``pumps.csv``) and put
    the behaviour on the confocal clock.

    Format-1 files (old pipeline, wrong offset sign) get their locomotion recomputed here from the
    raw stage / DLC arrays, with a warning; run ``g5ht nir recompute-locomotion`` to fix them on disk.
    """
    rez = load_rez_h5(rez_path, load_seg=load_seg, load_skeleton=load_skeleton, load_per_frame=load_per_frame)
    sync = load_sync_h5(sync_path)
    p = Params.from_json(params_path) if (params_path and os.path.exists(params_path)) else Params()
    c2n = sync["confocal_to_nir"]
    fi = np.asarray(rez["frame_indices"], int)
    nir_time = loco.nir_frame_times(fi, sync, p.save_nir_fps)
    hw = p.half_window_s if half_window_s is None else half_window_s

    recomputed = False
    lc = rez.get("locomotion") or {}
    if rez.get("format_version", 1) < 2 or lc.get("method") != loco.METHOD:
        print(f"[load_behavior] WARNING: {os.path.basename(rez_path)} has format-1 locomotion (image offset "
              f"added instead of subtracted); recomputing from pos_stage_mm / pos_feature. "
              f"Fix on disk with `g5ht nir recompute-locomotion`.")
        lc = loco.locomotion_from_raw(rez["pos_stage_mm"], rez["pos_feature"], nir_time, p, frame_indices=fi,
                                      half_window_s=hw)
        rez["locomotion"] = lc
        recomputed = True

    confocal_time = aggregate_to_confocal(nir_time, c2n)
    pos_conf = {part: aggregate_to_confocal(lc[f"pos_{part}_mm"], c2n) for part in loco.PARTS}
    kin = loco.signed_velocity(pos_conf, confocal_time, hw)
    velocity_confocal, speed_confocal = kin["velocity"], kin["speed"]
    reversals_nir = np.asarray(lc["reversal_mask"], bool)
    reversals_confocal = aggregate_to_confocal(reversals_nir.astype(float), c2n)

    am = np.asarray(rez.get("angle_matrix", np.zeros((0, 0))), float)
    vm = np.asarray(rez.get("valid_mask", np.ones(len(fi), bool)), bool)
    if am.size and am.shape[0] == vm.sum() and am.shape[0] != vm.size:
        full = np.full((vm.size, am.shape[1]), np.nan)
        full[vm] = am
        am = full
    angle_matrix_confocal = aggregate_to_confocal(am, c2n, circular=True) if am.size else np.zeros((len(c2n), 0))

    metrics_nir = _collect_metrics(rez)
    metrics_nir["reversal"] = reversals_nir.astype(float)
    n_nir = len(fi)
    metrics_confocal = {k: aggregate_to_confocal(v, c2n) for k, v in metrics_nir.items() if v.shape[0] == n_nir}
    # volume-clock kinematics replace the frame-averaged ones (same convention as the analysis notebooks)
    metrics_confocal["velocity"] = velocity_confocal
    metrics_confocal["speed"] = speed_confocal
    metrics_confocal["reversal"] = reversals_confocal
    metrics_confocal["reversal_from_velocity"] = loco.reversal_mask(velocity_confocal, confocal_time,
                                                                    p.reversal_thresh, p.reversal_min_s).astype(float)
    for part in loco.PARTS:
        metrics_confocal[f"pos_{part}_mm"] = pos_conf[part]

    pumping_times = pumping_rate_nir = pumping_rate_confocal = None
    if pumps_path is not None and os.path.exists(pumps_path):
        # onsets (s, NIR recording clock) -> rate counted in a centred window at every NIR frame / volume time
        pumping_times = load_pump_onsets(pumps_path)
        pumping_rate_nir = pumping_rate_at(pumping_times, nir_time, PUMP_WINDOW_S)
        pumping_rate_confocal = pumping_rate_at(pumping_times, confocal_time, PUMP_WINDOW_S)
        metrics_nir["pumping"] = pumping_rate_nir
        metrics_confocal["pumping"] = pumping_rate_confocal

    return BehaviorData(rez=rez, sync=sync, params=p, nir_time=nir_time, confocal_time=confocal_time,
                        velocity_nir=np.asarray(lc["velocity"], float), velocity_confocal=velocity_confocal,
                        speed_nir=np.asarray(lc["speed"], float), speed_confocal=speed_confocal,
                        reversals_nir=reversals_nir, reversals_confocal=reversals_confocal,
                        positions_confocal=pos_conf, angle_matrix_confocal=angle_matrix_confocal,
                        pumping_times=pumping_times, pumping_rate_nir=pumping_rate_nir,
                        pumping_rate_confocal=pumping_rate_confocal, metrics_nir=metrics_nir,
                        metrics_confocal=metrics_confocal, locomotion_recomputed=recomputed)
