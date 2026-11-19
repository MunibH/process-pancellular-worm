"""Every adjustable parameter of the flow-dynamics notebook (20), in one place.

    from g5ht_analysis.flowdyn.config import Config
    cfg = Config().with_(load=dict(worm='worm002'), eta=dict(n_shift=100))
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields

PX_UM = 1.08                       # µm per pixel of the straightened, binned projection


@dataclass
class LoadCfg:
    worm: str = 'worm001'
    signal: str = 'dRR0'           # 'dRR0' (z-max of the filtered ΔR/R₀) | 'dRR0_mean' | 'rfp' | 'gfp'
    tag: str = ''                  # Recording tag ('' = default registration)


@dataclass
class FlowCfg:
    sigma_xy: float = 2.0          # px, NaN-aware spatial smoothing of the input frames
    lowpass_hz: float = 0.0        # Hz, zero-phase low-pass of the input frames along time before the fit (0 = off)
    lowpass_order: int = 2         # order of that Butterworth filter
    denoise: str = 'none'          # 'none' | 'rate': smooth the rate of change over space and time, keep the static
                                   # pattern of the image (estimate.rate_denoise); applied after the low-pass
    denoise_px: float = 3.0        # px, spatial SD over which the rate of change is smoothed
    denoise_s: float = 3.0         # s, temporal SD (0 = space only)
    denoise_floor_pct: float = 2.0  # per-pixel floor b: this percentile over time
    sigma_d: float = 1.5           # frames / px, Gaussian of the derivative filters
    sigma_w_t: float = 6.0         # frames, temporal SD of the least-squares window
    sigma_w_xy: float = 5.0        # px, spatial SD of the least-squares window
    grad_mult: float = 2.0         # a tensor eigenvalue counts when > (grad_mult × noise gradient RMS)²
    gate_frac: tuple = (0.35, 0.55)   # signal gate: 0 below / 1 above these fractions of the display range
    gate_feather_px: float = 3.0
    display_pct: tuple = (1.0, 99.7)  # percentiles of the display range
    support_frac: float = 0.8      # a pixel is in the support when finite in ≥ this fraction of frames
    min_z: int = 5                 # ... and has ≥ this many valid planes
    erode_px: int = 3              # the field is reported on the support eroded by this
    min_finite: float = 0.5        # a frame is usable when ≥ this fraction of the support is finite
    min_cov: float = 0.3           # a window is usable when its weight coverage is ≥ this
    ridge: float = 1e-3            # ridge of the local solve, × mean tensor trace


@dataclass
class EventCfg:
    smooth_s: float = 8.0          # zigzag preset of notebooks 15 / 19 (global1d.config.PRESETS['zigzag'])
    prominence: float = 0.5
    prom_mode: str = 'sd'
    min_dur_s: float = 4.0
    units: str = 'z_pooled'        # units of the global signal S (global1d LoadCfg.units)
    source: str = 'cache'          # 'cache' (cache/worms/<worm>.npz) | 'recording'; falls back to 'recording'


@dataclass
class EtaCfg:
    win_s: tuple = (-15.0, 45.0)   # event-triggered window
    base_s: tuple = (-15.0, -2.0)  # baseline subtracted from signal panels
    n_shift: int = 200             # circular shifts of the event times for the null band
    min_shift_s: float = 60.0
    n_norm: int = 40               # samples of the time-normalised (0 → 1) event axis
    strips: int = 3                # D-V strips of the per-strip kymographs
    active_speed: float = 0.15     # µm/s, a pixel "moves" above this (extent / active fraction)


@dataclass
class ReleaseCfg:
    step_um: float = 20.0          # half-width of the two flanks compared by the step detector
    smooth_um: float = 6.0         # Gaussian smoothing of A-P profiles before localisation
    min_frames: int = 4            # a window needs this many frames
    n_boot: int = 200              # bootstrap resamples (over frames) of each position
    sink_win_s: float = 20.0       # the sink is measured over the first this many seconds of a fall (≤ its length)
    amp_frac: float = 0.3          # onset latency only where the local rise ≥ this × the largest local rise
    track_s: float = 4.0           # s, window of the running sign-flip track
    peak_win_um: float = 30.0      # the "signal maximum" and the profile width are those of the bump within this
                                   # distance of the event's source / sink (not of a brighter region elsewhere)


@dataclass
class KinCfg:
    floor_pct: float = 2.0         # per-position floor b(x): this percentile over time of the smoothed signal
    floor: str = 'pct'             # 'pct' (percentile floor) | 'trough' (level at the trough ending each fall)
    min_frames: int = 6            # frames needed for a rate
    min_amp_frac: float = 0.2      # rate only where the local amplitude ≥ this × the largest local amplitude
    coarse: int = 6                # native bins per coarse A-P bin (6.5 µm)
    n_perm: int = 500              # permutations of the heterogeneity test
    hp_um: float = 10.0            # spatial high-pass (Gaussian SD) for the feature-displacement test
    disp_lag_s: float = 4.0        # frame separation of the feature-displacement cross-correlation
    pad_frames: int = 3            # frames averaged for peak / trough profiles


@dataclass
class DecayCfg:
    """The decay section (notebook 20 §13, ``decay.py``)."""
    window: str = 'fall'           # frames that count as "decay": 'fall' (peak → trough of each zigzag fall) |
                                   # 'sink' (only its first release.sink_win_s)
    rate_sigma_s: float = 1.5      # s, temporal smoothing of the frames before ∂S/∂t (2-D maps)
    rate_sigma_px: float = 1.5     # px, spatial smoothing of the same
    min_amp_frac: float = 0.15     # fractional rates only where the mean S − b ≥ this × the display range
    min_frames_frac: float = 0.3   # ... and the pixel has values in ≥ this fraction of the decay frames
    min_est_frac: float = 0.1      # mean flow maps: drawn where the flow is estimated in ≥ this fraction of the frames
    phases: int = 3                # each decay is cut into this many equal parts (early … late) for the mean frames
    pre_s: float = 10.0            # aligned panels: seconds shown before the peak
    post_s: float = 45.0           # ... and after it
    lag_win_s: tuple = (-10.0, 20.0)   # the local peak of each position is searched in this window around the peak of S
    n_boot: int = 1000             # bootstrap resamples (over falls) of every A-P profile
    landmarks_um: dict = field(default_factory=dict)   # anatomical reference lines on the A-P axes of §13:
                                   # {'name': µm from the nose}; empty = none drawn


@dataclass
class StyleCfg:
    preset: str = 'default'
    font: int = 10
    rise_color: str = '#e08214'
    fall_color: str = '#5e3c99'
    source_color: str = '#1a9850'
    sink_color: str = '#d73027'
    width: float = 15.0
    row_h: float = 2.3
    u_lim: float = None            # µm/s, colour limit of velocity kymographs (None: 98th percentile)
    save: bool = False
    formats: tuple = ('png',)


@dataclass
class Config:
    load: LoadCfg = field(default_factory=LoadCfg)
    flow: FlowCfg = field(default_factory=FlowCfg)
    events: EventCfg = field(default_factory=EventCfg)
    eta: EtaCfg = field(default_factory=EtaCfg)
    release: ReleaseCfg = field(default_factory=ReleaseCfg)
    kin: KinCfg = field(default_factory=KinCfg)
    decay: DecayCfg = field(default_factory=DecayCfg)
    style: StyleCfg = field(default_factory=StyleCfg)

    SECTIONS = ('load', 'flow', 'events', 'eta', 'release', 'kin', 'decay', 'style')

    def with_(self, **sections) -> 'Config':
        """Copy with fields replaced: ``cfg.with_(load=dict(worm='worm002'), flow=dict(sigma_w_t=8))``."""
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
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in self.SECTIONS
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])

    def flow_params(self) -> dict:
        """The parameters a flow cache depends on (stored with it and checked on load)."""
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self.flow).items()}
        if d['denoise'] == 'none':                         # off: its settings do not matter to a cache
            d.update(denoise_px=0.0, denoise_s=0.0, denoise_floor_pct=0.0)
        d['signal'] = self.load.signal
        return d
