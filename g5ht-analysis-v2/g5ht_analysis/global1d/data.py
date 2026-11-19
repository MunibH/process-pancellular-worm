"""Load one recording as a per-volume table of the 1-D global signal and behaviour, in the chosen units.

    from g5ht_analysis.global1d import config, data
    cfg = config.Config(); cfg.load.worm = 'worm001'
    d = data.load(cfg)          # d.D (table), d.t, d.y, d.dt, d.units_label, d.worms (for velocity_coupling / scale_metrics)

Sources
    'cache'      cache/worms/<worm>.npz (``g5ht-analysis normalization --stage cache``): post-encounter only, from
                 encounter + 30 s. Fast; what notebooks 03 / 07 use.
    'recording'  ``common.recording.Recording`` (reads preprocessed.zarr): any window, any trace column. Slower.

Units (the signal is always centred on its own mean over the window)
    raw        ΔR/R
    z_worm     / SD of this worm's signal (every worm then has SD 1: hides amplitude differences)
    z_pooled   / RMS over every cached worm of their SDs (one constant for all worms; = normalization 'z_pooled')
    snr_noise  / this worm's frame-to-frame noise (MAD of the first difference / √2)

Columns of ``D`` (one row per volume), as produced by ``signal_behavior.prepare`` + ``prepare.add_behaviour_columns``:
    t (s from encounter), S (signal, units), S_s / dS (smoothed / derivative, prep.smooth_s), S_bp / phase / amp /
    cycle (Hilbert cycle), velocity (mm/s, NIR), vel_lp (0.2 Hz low-passed), speed, speed_lp, head_curv_lp,
    head_move, pump_lp, state (+1 / 0 / -1 by prep.state_from and prep.v_thresh), is_forward / is_pause /
    is_reverse, rev (1 while reversing, prep.reversal_rule), frame_ok.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..common.events import merged_reverse, threshold_states
from ..common.paths import cache_dir
from ..common.registry import ALL
from ..common.signals import runs
from .config import Config

SIGNAL_LABELS = {'S': 'S = global_zmip', 'm0': 'm0 = kymograph A-P mean', 'global_zmip': 'S = global_zmip',
                 'population_dRR0': 'm0 = kymograph A-P mean'}
UNIT_LABELS = {'raw': 'ΔR/R (mean removed)', 'z_worm': 'worm SD', 'z_pooled': 'pooled SD',
               'snr_noise': 'frame noise SD'}


@dataclass
class Data:
    name: str
    group: str
    dt: float
    t_enc: float
    units: str
    scale: float                  # signal units = (ΔR/R − centre) / scale
    centre: float
    signal: str
    D: pd.DataFrame
    cfg: Config
    extra: dict = field(default_factory=dict)

    @property
    def t(self) -> np.ndarray:
        return self.D['t'].to_numpy(float)

    @property
    def y(self) -> np.ndarray:
        return self.D['S'].to_numpy(float)

    @property
    def units_label(self) -> str:
        s = UNIT_LABELS.get(self.units, self.units)
        return s if self.units == 'raw' else f'{s} (1 = {self.scale:.3g} ΔR/R)'

    @property
    def signal_label(self) -> str:
        return SIGNAL_LABELS.get(self.signal, self.signal)

    @property
    def rev_onsets(self) -> np.ndarray:
        r = self.D['rev'].to_numpy(float)
        return np.array([a for a, b in runs(r == 1)], int)

    @property
    def W(self) -> dict:
        """The worm dict the pooled modules (velocity_coupling, scale_metrics) expect, with S already in units:
        pass ``method='raw'`` to them so they do not rescale again."""
        n = len(self.D)
        return dict(name=self.name, group=self.group, dt=self.dt, t_enc=self.t_enc, D=self.D,
                    kymo=self.extra.get('kymo', np.full((n, 1), np.nan)),
                    null_region=self.extra.get('null_region', np.full(n, np.nan)))

    @property
    def worms(self) -> dict:
        return {self.name: self.W}

    def describe(self) -> pd.Series:
        D = self.D
        return pd.Series({'worm': self.name, 'group': self.group, 'source': self.cfg.load.source,
                          'signal': self.signal_label, 'window': self.cfg.load.window, 'units': self.units_label,
                          'volumes': len(D), 'dt (s)': round(self.dt, 4), 'duration (s)': round(len(D) * self.dt, 1),
                          'encounter (s, recording clock)': self.t_enc,
                          't range (s from encounter)': (round(D.t.iloc[0], 1), round(D.t.iloc[-1], 1)),
                          'NaN fraction (signal)': round(float(np.isnan(self.y).mean()), 3),
                          'SD (units)': round(float(np.nanstd(self.y)), 3),
                          'reversal onsets': len(self.rev_onsets),
                          'time forward / pause / reverse': tuple(round(float(D[f'is_{k}'].mean()), 2)
                                                                  for k in ('forward', 'pause', 'reverse'))})


# ----------------------------------------------------------------------------- units
_POOLED = {}


def _cache_signal(z, signal: str) -> np.ndarray:
    if signal == 'S':
        return z['D_S'].astype(float)
    if signal == 'm0':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(z['kymo'].astype(float), 1)
    raise KeyError(f"cache source has signals 'S' and 'm0', not {signal!r} (use source='recording')")


def pooled_sd(signal: str = 'S') -> float:
    """RMS over every cached worm (cache/worms) of the post-encounter SD of ``signal`` (= normalization 'z_pooled')."""
    key = 'm0' if signal in ('m0', 'population_dRR0') else 'S'
    if key not in _POOLED:
        d = cache_dir('worms', create=False)
        sds = []
        for n in ALL:
            f = os.path.join(d, f'{n}.npz')
            if os.path.exists(f):
                with np.load(f) as z:
                    sds.append(np.nanstd(_cache_signal(z, key)))
        if not sds:
            raise FileNotFoundError(f'no worm caches in {d}: run g5ht-analysis slurm normalization --stage cache')
        _POOLED[key] = float(np.sqrt(np.mean(np.square(sds))))
    return _POOLED[key]


def _scale(x: np.ndarray, units: str, signal: str) -> float:
    f = x[np.isfinite(x)]
    if units == 'raw':
        return 1.0
    if units == 'z_worm':
        return float(np.std(f))
    if units == 'z_pooled':
        return pooled_sd(signal)
    if units == 'snr_noise':
        d = np.diff(x)
        d = d[np.isfinite(d)]
        return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
    raise ValueError(f'units {units!r}: one of {list(UNIT_LABELS)}')


# ----------------------------------------------------------------------------- loading
def _from_cache(cfg: Config) -> dict:
    L = cfg.load
    f = os.path.join(cache_dir('worms', create=False), f'{L.worm}.npz')
    if not os.path.exists(f):
        raise FileNotFoundError(f'{f} missing: g5ht-analysis normalization --stage cache --worm {L.worm} '
                                "(or cfg.load.source = 'recording')")
    if L.window != 'post':
        print(f"[global1d] the cache holds the post-encounter window only: window={L.window!r} -> 'post'")
    with np.load(f, allow_pickle=False) as z:
        t_enc = float(z['t_enc'])
        t = z['D_t'].astype(float)
        nan = np.full(t.size, np.nan)
        out = dict(name=L.worm, group=str(z['group']), t_abs=t + (t_enc if np.isfinite(t_enc) else 0.0),
                   t_enc=t_enc if np.isfinite(t_enc) else None, sig=_cache_signal(z, L.signal),
                   velocity=z['D_velocity'].astype(float), speed=z['D_speed'].astype(float),
                   head_curv=z['head_curv'].astype(float) if 'head_curv' in z.files else nan,
                   pumping=z['D_pumping'].astype(float) if 'D_pumping' in z.files else nan,
                   reversal=z['D_reversal'].astype(float) if 'D_reversal' in z.files else None,
                   frame_ok=z['frame_ok'].astype(bool), null_region=z['null_region'].astype(float),
                   kymo=z['kymo'].astype(float), window='post')
    return out


def _from_recording(cfg: Config) -> dict:
    from ..common.recording import Recording
    L = cfg.load
    R = Recording(ALL[L.worm].nd2, tag=L.tag, raw=False)
    tr = R.traces()
    col = {'S': 'global_zmip', 'm0': 'population_dRR0'}.get(L.signal, L.signal)
    if col not in tr:
        raise KeyError(f'{col!r} not in Recording.traces(); columns: {list(tr.columns)}')
    nan = np.full(len(tr), np.nan)
    get = lambda c: tr[c].to_numpy(float) if c in tr else nan          # noqa: E731
    t_enc = float(R.t_s[R.enc]) if R.enc is not None else None
    return dict(name=L.worm, group=ALL[L.worm].group, t_abs=tr['t_s'].to_numpy(float), t_enc=t_enc,
                sig=tr[col].to_numpy(float), velocity=get('velocity'), speed=get('speed'),
                head_curv=get('posture_head_curv'), pumping=get('pumping'),
                reversal=get('reversal') if 'reversal' in tr else None, frame_ok=tr['frame_ok'].to_numpy(bool),
                null_region=get('null_region_t'), kymo=None, window=L.window)


def load(cfg: Config | None = None, **load_overrides) -> Data:
    """One recording as ``Data`` (see the module docstring). ``load_overrides`` replace ``cfg.load`` fields."""
    cfg = Config() if cfg is None else cfg
    if load_overrides:
        cfg = cfg.with_(load=load_overrides)
    return from_raw(_from_cache(cfg) if cfg.load.source == 'cache' else _from_recording(cfg), cfg)


def from_raw(r: dict, cfg: Config) -> Data:
    """``Data`` from a raw per-volume dict (keys of ``_from_cache`` / ``_from_recording`` / ``browse.raw_from_nd2``):
    name, group, t_abs, t_enc (None = no label), sig, velocity, speed, head_curv, pumping, reversal, frame_ok,
    null_region, kymo, window."""
    from ..behavior import signal_behavior as sb
    from ..common.prepare import add_behaviour_columns

    L, P = cfg.load, cfg.prep
    t_enc, window = r['t_enc'], r['window']
    t = r['t_abs'] - (t_enc if t_enc is not None else 0.0)
    if t_enc is None or window == 'all':
        keep = np.ones(t.size, bool)
    elif window == 'post':
        keep = t >= L.t_skip_s
    elif window == 'pre':
        keep = t < 0
    else:
        raise ValueError(f'window {window!r}: post | pre | all')
    x = r['sig']
    centre = float(np.nanmean(x[keep]))
    scale = _scale(x[keep], L.units, L.signal)
    tr = pd.DataFrame({'t_s': r['t_abs'], 'sig': (x - centre) / scale, 'velocity': r['velocity'], 'speed': r['speed']})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        D = sb.prepare(tr, t_enc=t_enc, signal='sig', window=window, t_skip_s=L.t_skip_s, smooth_s=P.smooth_s,
                       vel_smooth_s=P.vel_smooth_s, v_thresh=P.v_thresh, max_gap_s=P.max_gap_s, band_s=tuple(P.band_s))
    assert keep.sum() == len(D), (keep.sum(), len(D))
    dt = D.attrs['dt']
    add_behaviour_columns(D, dt, r['head_curv'][keep], pumping=r['pumping'][keep])
    v = D['vel_lp' if P.state_from == 'vel_lp' else 'velocity'].to_numpy(float)
    st = threshold_states(v, P.v_thresh)
    D['state'] = st
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        D[f'is_{name}'] = np.where(np.isfinite(st), (st == k).astype(float), np.nan)
    if P.reversal_rule == 'nir' and r['reversal'] is not None:
        D['rev'] = r['reversal'][keep]
    elif P.reversal_rule == 'threshold':
        D['rev'] = np.where(np.isfinite(st), (st == -1).astype(float), np.nan)
    else:
        if P.reversal_rule == 'nir':
            print('[global1d] no NIR reversal mask in this source: reversal_rule -> merged')
        D['rev'] = merged_reverse(D['velocity'].to_numpy(float), dt)
    D['frame_ok'] = r['frame_ok'][keep]
    D.attrs.update(signal=SIGNAL_LABELS.get(L.signal, L.signal), units=L.units, worm=r['name'], v_thresh=P.v_thresh)
    extra = dict(null_region=r['null_region'][keep])
    if r['kymo'] is not None:
        extra['kymo'] = r['kymo'][keep]
    return Data(name=r['name'], group=r['group'], dt=dt, t_enc=np.nan if t_enc is None else t_enc, units=L.units,
                scale=scale, centre=centre, signal=L.signal, D=D, cfg=cfg, extra=extra)


def available(source: str = 'cache') -> list:
    """Worms that can be loaded from ``source`` ('cache': those with cache/worms/<worm>.npz)."""
    if source != 'cache':
        return list(ALL)
    d = cache_dir('worms', create=False)
    return [n for n in ALL if os.path.exists(os.path.join(d, f'{n}.npz'))]
