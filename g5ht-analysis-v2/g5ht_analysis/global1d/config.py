"""Every adjustable parameter of the 1-D global-signal notebook, in one place.

    from g5ht_analysis.global1d.config import Config
    cfg = Config()                                  # defaults
    cfg.load.worm = 'worm003'                       # change one field ...
    cfg = cfg.with_(detect=dict(method='zigzag', smooth_s=10))   # ... or several, returning a copy

Sections
    load     which recording, which 1-D signal, which window, which units
    prep     smoothing / states for the readouts reused from ``behavior.signal_behavior`` (dS/dt, phase, states)
    detect   rise / fall detection (``excursions.detect``)
    metrics  per-event metric options (``excursions.measure``)
    style    figure knobs (colours, sizes, font preset, saving)

``PRESETS`` reproduces the two peak rules used before this notebook, so they can be compared like for like.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields


@dataclass
class LoadCfg:
    worm: str = 'worm001'
    source: str = 'cache'          # 'cache' = cache/worms/<worm>.npz (post-encounter, fast) | 'recording' (preprocessed.zarr)
    signal: str = 'S'              # 'S' = global_zmip (mean of the z-max projection) | 'm0' = A-P mean of the kymograph
                                   # | (source='recording') any column of Recording.traces(), e.g. 'population_dRR0'
    window: str = 'post'           # 'post' (encounter + t_skip_s on) | 'pre' | 'all'  (cache source: always post)
    t_skip_s: float = 30.0         # s after the encounter dropped (the step response at the encounter)
    units: str = 'z_pooled'        # 'raw' (ΔR/R, mean removed) | 'z_worm' (/ this worm's SD) | 'z_pooled'
                                   # (/ RMS of every cached worm's SD: comparable across worms) | 'snr_noise' (/ frame noise)
    tag: str = ''                  # Recording tag (source='recording'): '' = default registration, 'elastix', ...


@dataclass
class PrepCfg:
    smooth_s: float = 8.0          # s, Savitzky–Golay window of S_s and dS (signal_behavior.prepare)
    vel_smooth_s: float = 3.0
    band_s: tuple = (40.0, 250.0)  # s, periods kept for the Hilbert cycle phase
    max_gap_s: float = 5.0         # s, NaN gaps up to this are interpolated; longer gaps split the trace
    v_thresh: float = 0.01         # mm/s, |velocity| below = pause
    state_from: str = 'vel_lp'     # 'vel_lp' (low-passed velocity, notebook 03) | 'velocity' (raw, notebook 00)
    reversal_rule: str = 'merged'  # reversal onsets from: 'merged' (rev_glm: v < -2 µm/s, gaps < 5 s stitched,
                                   # bouts < 1 s dropped) | 'nir' (NIR reversal mask) | 'threshold' (state == -1)


@dataclass
class DetectCfg:
    method: str = 'zigzag'         # 'zigzag' | 'find_peaks' (legacy) | 'derivative'
    smoother: str = 'savgol'       # 'savgol' (order 2, window smooth_s) | 'lowpass' (Butterworth, cutoff 1/smooth_s Hz) | 'none'
    smooth_s: float = 8.0          # s
    deriv_s: float = 5.0           # s, Savitzky–Golay window of the derivative used for slopes (legacy decays: 5 s)
    prominence: float = 0.5        # minimum rise / fall amplitude, in units of prom_mode
    prom_mode: str = 'sd'          # 'sd' (× SD of the smoothed trace) | 'abs' (signal units) | 'noise' (× SD of
                                   # smoothed white noise at the frame-noise level, see validation.noise_floor)
    min_sep_s: float = 8.0         # s, find_peaks only: minimum distance between two peaks (or two troughs)
    slope_thr: float = 0.05        # derivative only: |dS/dt| threshold, in units of prom_mode per s ('sd': SD/s)
    merge_s: float = 3.0           # s, derivative only: runs closer than this merge
    min_dur_s: float = 4.0         # s, events shorter than this are flagged 'short' (kept in the table)
    max_gap_s: float = 5.0         # s, longer NaN gaps split the trace; extrema are never paired across a gap
    edge_s: float = 5.0            # s, an extremum this close to the window edge or a gap is flagged 'edge' (its
                                   # event is incomplete: the true extremum may lie outside / smoothing edge effects)


@dataclass
class MetricsCfg:
    fit_exp: bool = True           # fit c + a·exp(-(t - t0)/τ) to each event (raw trace)
    fit_on: str = 'raw'            # 'raw' | 'smooth': the trace the exponential is fitted to
    fit_from: str = 't10'          # 't10' (from the 10 % point: ignores a flat stretch at the extremum) | 't0'
    tau_max_frac: float = 2.0      # τ counts as measured (tau_ok) only if τ < this × the fitted span ...
    tau_min_r2_gain: float = 0.0   # ... and R²(exponential) ≥ R²(line) + this; otherwise the event is ~linear
    levels: tuple = (0.1, 0.5, 0.9)   # fractions of the amplitude completed (t10 / t50 / t90)
    horizon_s: float = 10.0        # s, "reversal within horizon after the event start" (legacy decays: 10 s)
    pad_s: float = 15.0            # s, context shown around each event in the gallery
    exclude_short: bool = True     # summaries / aligned averages skip 'short' events
    exclude_incomplete: bool = True   # ... and events cut by the recording edge or a gap


@dataclass
class StyleCfg:
    preset: str = 'default'        # common.style.set_style preset: 'default' | 'presentation' | 'story'
    font: int = 10
    rise_color: str = '#e08214'    # orange
    fall_color: str = '#5e3c99'    # purple
    raw_color: str = '0.65'
    smooth_color: str = '#1b7837'  # sensor green (style.GROUP_COLORS['g5ht'])
    fit_color: str = '#d6604d'
    width: float = 15.0            # inches, full-width figures
    row_h: float = 2.2             # inches per stacked row
    gallery_cols: int = 5
    gallery_rows: int = 4
    save: bool = False             # True: every figure helper that receives cfg also saves to figures/global1d/
    formats: tuple = ('png',)


@dataclass
class Config:
    load: LoadCfg = field(default_factory=LoadCfg)
    prep: PrepCfg = field(default_factory=PrepCfg)
    detect: DetectCfg = field(default_factory=DetectCfg)
    metrics: MetricsCfg = field(default_factory=MetricsCfg)
    style: StyleCfg = field(default_factory=StyleCfg)

    def with_(self, **sections) -> 'Config':
        """Copy with fields replaced: ``cfg.with_(detect=dict(method='zigzag'), load=dict(worm='worm002'))``."""
        out = copy.deepcopy(self)
        for sec, kv in sections.items():
            obj = getattr(out, sec)
            names = {f.name for f in fields(obj)}
            for k, v in kv.items():
                if k not in names:
                    raise KeyError(f'{sec}.{k} is not a parameter; one of {sorted(names)}')
                setattr(obj, k, v)
        return out

    def table(self):
        """Every parameter as a (section, name) -> value table, for printing at the top of a notebook."""
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in ('load', 'prep', 'detect', 'metrics', 'style')
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])


# The two peak rules used before this notebook, as detect-section overrides (apply with cfg.with_(detect=...)):
PRESETS = {
    # behavior.signal_behavior.find_events (notebook 00 §3b, velocity_coupling.signal_triggered_velocity):
    # independent scipy find_peaks on S_s (Savitzky–Golay 20 s in the worm cache), prominence 0.5 × SD(S_s),
    # min distance 40 s. Used only for peak / trough-triggered averages (no rises / falls were paired).
    'signal_behavior': dict(method='find_peaks', smoother='savgol', smooth_s=20.0, prominence=0.5, prom_mode='sd',
                            min_sep_s=40.0),
    # reversals.decay_compare.falls_of (notebook 07 §9): find_peaks on the kymograph mean m0 (pooled SD units),
    # Savitzky–Golay 5 s, prominence 0.5 pooled SD, distance 8 s; a fall = a peak to the next trough with no peak
    # between. Use with load.signal='m0', load.units='z_pooled' to come closest (07 uses the kymograph's own pooled SD).
    'decay_compare': dict(method='find_peaks', smoother='savgol', smooth_s=5.0, prominence=0.5, prom_mode='abs',
                          min_sep_s=8.0, deriv_s=5.0),
    # the new default
    'zigzag': dict(method='zigzag', smoother='savgol', smooth_s=8.0, prominence=0.5, prom_mode='sd'),
    # derivative runs (generalises decay_compare.decays_of: dm0/dt < -0.05 pooled SD/s), extended to the extrema
    'derivative': dict(method='derivative', smoother='savgol', smooth_s=8.0, deriv_s=5.0, slope_thr=0.05,
                       prom_mode='sd', prominence=0.5),
}
