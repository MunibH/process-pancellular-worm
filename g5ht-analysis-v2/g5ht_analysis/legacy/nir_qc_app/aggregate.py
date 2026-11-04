# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/aggregate.py
# Verbatim legacy code; reads nir_rez.h5 (format 1; velocity sign bug, see g5ht-processing GUIDE Appendix A). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
# aggregate.py 
"""Transform NIR-rate behavioural metrics into the confocal timeframe.

NIR frame rate (20 Hz) and then transformed into the confocal timeframe 
by averaging together all NIR frames that fall within each confocal volume 
(using the sync mapping ``confocal_to_nir``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import nir.nir_utils as nru
from nir.params import Params

from scipy.signal import butter, filtfilt, lfilter


def temporal_lowpass_2d(vol_tf, fps, cutoff_hz, order, causal=True):
    """
    Butterworth low-pass along TIME (axis 0). NaN-safe -- only voxels finite
    across ALL frames are filtered; the rest stay NaN.

    excepts a numpy array of shape (t, N), where N are features/voxels/etc

    cfg.lowpass_causal=True  -> lfilter: causal, no future-sample leakage,
                                 introduces phase lag (use before correlating
                                 with behavior, to avoid look-ahead bias).
    cfg.lowpass_causal=False -> filtfilt: zero-phase, acausal (uses future
                                 samples), better waveform fidelity for
                                 pure signal-quality inspection.
    """

    T = vol_tf.shape[0]
    flat = vol_tf
    out = np.full_like(flat, np.nan)
    valid_cols = np.all(np.isfinite(flat), axis=0)
    b, a = butter(order, cutoff_hz / (fps / 2), btype='low')
    if causal:
        out[:, valid_cols] = lfilter(b, a, flat[:, valid_cols], axis=0)
    else:
        out[:, valid_cols] = filtfilt(b, a, flat[:, valid_cols], axis=0)
    return out

def _circ_mean(a, axis=0):
    """Circular mean of angles (rad), ignoring NaNs."""
    a = np.asarray(a, float)
    s = np.nansum(np.sin(a), axis=axis)
    c = np.nansum(np.cos(a), axis=axis)
    return np.arctan2(s, c)


def aggregate_to_confocal(values, confocal_to_nir, circular: bool = False):
    """Average a NIR-rate metric over the NIR frames of each confocal volume.

    Parameters
    ----------
    values : (n_nir,) or (n_nir, d) array of per-NIR-frame values.
    confocal_to_nir : list of int arrays; entry v holds the NIR-frame indices
                      belonging to confocal volume v (from `sync`).
    circular : if True, use a circular mean (for true angles, e.g. θ_{1,2}).
               Otherwise a plain nan-mean (velocity, curvatures, ang. vel.).

    Returns
    -------
    (n_confocal,) or (n_confocal, d) array; NaN for volumes with no NIR frames
    (or only-NaN values).
    """
    values = np.asarray(values, float)
    n_conf = len(confocal_to_nir)
    out_shape = (n_conf,) if values.ndim == 1 else (n_conf,) + values.shape[1:]
    out = np.full(out_shape, np.nan)

    for i, idx in enumerate(confocal_to_nir):
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        vals = values[idx]
        if not np.isfinite(vals).any():
            continue
        if circular:
            out[i] = _circ_mean(vals, axis=0)
        else:
            with np.errstate(invalid='ignore'):
                out[i] = np.nanmean(vals, axis=0)
    return out

def sync_pumping_to_confocal(pumping_rate, pumping_times, confocal_time, max_gap=None):
    """
    Interpolate a pumping-rate trace (sampled at its own timestamps,
    `pumping_times`, in seconds -- NOT on the NIR frame grid) onto the
    confocal time base.

    Parameters
    ----------
    pumping_rate : (n_pump,) or (n_pump, 1) array
        Pumping rate (e.g. bpm), already smoothed.
    pumping_times : (n_pump,) array
        Timestamps (sec, same clock as `nir_time`) for each pumping_rate sample.
    confocal_time : (n_confocal,) array
        Per-volume timestamps (sec), from
        `aggregate_to_confocal(nir_time, sync['confocal_to_nir'])`.
    max_gap : float or None
        If given, any confocal sample whose nearest pumping timestamp is
        farther than `max_gap` seconds away is set to NaN. Use this to avoid
        silently extrapolating pumping rate across long gaps (e.g. before
        the pump-detection trace starts, or if pumping stops being tracked).

    Returns
    -------
    pumping_confocal : (n_confocal,) array
    """
    pumping_rate = np.asarray(pumping_rate, float).ravel()
    pumping_times = np.asarray(pumping_times, float).ravel()
    confocal_time = np.asarray(confocal_time, float).ravel()

    # sort by time (should already be sorted, but be safe)
    order = np.argsort(pumping_times)
    pumping_times = pumping_times[order]
    pumping_rate = pumping_rate[order]

    # drop any NaNs in the source trace before interpolating
    good = np.isfinite(pumping_rate) & np.isfinite(pumping_times)
    pumping_times = pumping_times[good]
    pumping_rate = pumping_rate[good]

    out = np.full(confocal_time.shape, np.nan)
    valid_conf = np.isfinite(confocal_time)

    if pumping_times.size >= 2:
        out[valid_conf] = np.interp(
            confocal_time[valid_conf], pumping_times, pumping_rate,
            left=np.nan, right=np.nan,   # don't extrapolate past the ends
        )

        if max_gap is not None:
            ct = confocal_time[valid_conf]
            idx = np.searchsorted(pumping_times, ct)
            idx = np.clip(idx, 1, len(pumping_times) - 1)
            left_t, right_t = pumping_times[idx - 1], pumping_times[idx]
            nearest_gap = np.minimum(np.abs(ct - left_t), np.abs(ct - right_t))
            tmp = out[valid_conf]
            tmp[nearest_gap > max_gap] = np.nan
            out[valid_conf] = tmp

    return out


@dataclass
class BehaviorData:
    """Bundle of NIR behavior data, synced to the confocal-volume clock."""
    rez: dict
    sync: dict
    params: Params
    nir_time: np.ndarray
    confocal_time: np.ndarray
    velocity_nir: np.ndarray
    velocity_confocal: np.ndarray
    reversals_nir: np.ndarray
    reversals_confocal: np.ndarray
    angle_matrix_confocal: np.ndarray
    pumping_times: np.ndarray
    pumping_rate_nir: np.ndarray
    pumping_rate_confocal: np.ndarray
    metrics_nir: dict = field(default_factory=dict)       # every 1-D metric, NIR rate
    metrics_confocal: dict = field(default_factory=dict)  # ... and confocal rate


    # ---- clock conversions ------------------------------------------------
    def nir_index_to_volume(self, i):
        n2c = np.asarray(self.sync['nir_to_confocal'])
        return int(n2c[i]) if 0 <= i < n2c.size and np.isfinite(n2c[i]) else None

    def volume_to_nir_index(self, v, how='middle'):
        ii = np.asarray(self.sync['confocal_to_nir'][int(v)], int)
        if ii.size == 0:
            return None
        return int(ii[0] if how == 'first' else ii[-1] if how == 'last' else ii[ii.size // 2])

    def raw_nir_frame(self, i):
        """Analysis index -> frame number inside img_nir."""
        return int(np.asarray(self.rez['frame_indices'], int)[i])

    def to_confocal(self, values, circular=False):
        return aggregate_to_confocal(values, self.sync['confocal_to_nir'], circular=circular)

    def trace(self, name, clock='confocal'):
        d = self.metrics_confocal if clock == 'confocal' else self.metrics_nir
        return d.get(name)

    def panels(self, names=('velocity', 'speed', 'reversal_mask', 'angular_velocity',
                            'body_curvature', 'head_angle')):
        """[(label, x, y), ...] ready for plotting on the confocal clock."""
        out = []
        for n in names:
            y = self.metrics_confocal.get(n)
            if y is None or np.ndim(y) != 1:
                continue
            out.append((n, self.confocal_time, np.asarray(y, float)))
        return out


def _collect_metrics(rez, groups=('locomotion', 'posture', 'confocal')):
    """Flatten all per-NIR-frame 1-D/2-D metric arrays from the rez dict."""
    metrics = {}
    for g in groups:
        for k, v in (rez.get(g) or {}).items():
            v = np.asarray(v)
            if v.ndim in (1, 2) and v.shape[0] > 1:
                metrics[k if k not in metrics else f'{g}.{k}'] = v.astype(float)
    return metrics


def load_behavior(nir_path, sync_path, params_path=None, pumps_path=None, load_seg=False, load_skeleton=False,
                  load_per_frame=True):
    """
    Load NIR results + sync mapping + params in one call, and precompute the
    confocal-rate behavior traces used throughout the notebook (velocity,
    reversals, body-angle kymograph) so this boilerplate isn't repeated.

    nir_path, sync_path : paths to nir_rez.h5 / sync_results.h5
    params_path         : path to nir_params.json, or None to use defaults
    """
    rez = nru.load_rez_h5(nir_path, load_seg=load_seg, load_skeleton=load_skeleton, load_per_frame=load_per_frame)
    sync = nru.load_sync_h5(sync_path)
    if params_path is not None and os.path.exists(params_path):
        p = Params(**json.load(open(params_path, 'r')))
    else:
        p = Params()

    velocity_nir = rez['locomotion']['velocity']
    velocity_confocal = aggregate_to_confocal(velocity_nir, sync['confocal_to_nir'])
    reversals_nir = rez['locomotion']['reversal_mask']
    reversals_confocal = aggregate_to_confocal(reversals_nir, sync['confocal_to_nir'])

    nir_time = np.array(rez['frame_indices']) / p.save_nir_fps
    confocal_time = aggregate_to_confocal(nir_time, sync['confocal_to_nir'])
    # angle_matrix holds VALID frames only; expand to all NIR frames before indexing by NIR frame number
    am = np.asarray(rez['angle_matrix'], float)
    vm = np.asarray(rez.get('valid_mask', np.ones(len(rez['frame_indices']), bool)), bool)
    if am.shape[0] == vm.sum() and am.shape[0] != vm.size:
        full = np.full((vm.size, am.shape[1]), np.nan)
        full[vm] = am
        am = full
    angle_matrix_confocal = aggregate_to_confocal(am, sync['confocal_to_nir'], circular=True)

    metrics_nir = _collect_metrics(rez)
    n_nir = len(rez['frame_indices'])
    metrics_confocal = {k: aggregate_to_confocal(v, sync['confocal_to_nir'])
                        for k, v in metrics_nir.items() if v.shape[0] == n_nir}

    # --- pumping (own timestamps, not on the NIR frames) ---
    unit = 'hz'
    unit_key = 'rate_' + unit
    pumping_times = None
    pumping_rate_nir = None
    pumping_rate_confocal = None
    if pumps_path is not None and os.path.exists(pumps_path):
        pumps_df = pd.read_csv(pumps_path)
        pumps_sec = pumps_df['pumps.onset'].values / 1000.0
        rolling_df = nru.compute_pumping_rate(
            pumps_sec, method="rolling", window_size=2.0, unit=unit
        )
        pumping_rate_nir = temporal_lowpass_2d(
            rolling_df[unit_key].values.reshape(-1, 1), 5, 1.0, 1
        ).ravel()
        pumping_times = rolling_df['time_sec'].values

        pumping_rate_confocal = sync_pumping_to_confocal(
            pumping_rate_nir, pumping_times, confocal_time
        )

    return BehaviorData(
        rez=rez, sync=sync, params=p,
        nir_time=nir_time, confocal_time=confocal_time,
        velocity_nir=velocity_nir, velocity_confocal=velocity_confocal,
        reversals_nir=reversals_nir, reversals_confocal=reversals_confocal,
        angle_matrix_confocal=angle_matrix_confocal,
        metrics_nir=metrics_nir,
        metrics_confocal=metrics_confocal,
        pumping_times=pumping_times,
        pumping_rate_nir=pumping_rate_nir,
        pumping_rate_confocal=pumping_rate_confocal,
    )