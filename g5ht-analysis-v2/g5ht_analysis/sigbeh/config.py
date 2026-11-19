"""Parameters of notebook 19. Times in seconds; velocity / speed in µm/s; angles in degrees."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..nose.config import Config as _NoseConfig


@dataclass
class EnvCfg:
    """Envelope of v_posture (``envelope``)."""
    win_s: float = 2.0             # s, window of the running maximum / minimum (about one bending cycle; shorter
                                   # follows single swings, longer blurs changes in vigour)
    method: str = 'rolling'        # 'rolling' (running max / min, then a moving average of the same length) |
                                   # 'peaks' (straight lines through the local maxima / minima)
    min_valid_frac: float = 0.5    # a volume's envelope is NaN when fewer of its NIR frames have one


@dataclass
class MotionCfg:
    """Motion energy (``motion``): posture change and translation on one scale, combined in quadrature."""
    win_s: float | None = None     # s, window of the envelope of v_posture and of the speed average; None = env.win_s
    clip_k: float | None = 3.0     # v_posture above clip_k x its 95th percentile is a tracking glitch (50-140 rad/s;
                                   # real values stay below ~25): short runs interpolated, long clipped; None = off
    posture: str = 'envelope'      # posture term: 'envelope' (upper envelope of v_posture) | 'mean' (moving average)
    norm: str = 'p95'              # scale of each term: 'p95' | 'p99' (0 stays 0, that percentile -> 1) | 'minmax' |
                                   # 'mad' (median -> 0, robust SD -> 1) | 'floor' (5th pct -> 0, 95th -> 1)
    combine: str = 'quad'          # 'quad' sqrt(w_p P^2 + w_s T^2) | 'quad_ivar' | 'pc1' | 'sum' | 'max'
    weights: tuple = (0.5, 0.5)    # (posture, translation) weights of 'quad'
    v_ref: float | None = None     # rad/s: fixed scale of the envelope instead of this worm's percentile ...
    v_ref_inst: float | None = None   # ... of the instantaneous v_posture (motion_inst) ...
    speed_ref: float | None = None    # ... and of speed (µm/s). Set all three to compare amounts BETWEEN worms
    min_valid_frac: float = 0.5    # a volume's motion energy is NaN when fewer of its NIR frames have one


@dataclass
class BehCfg:
    """Which behaviour columns the analyses loop over (``data.BEH`` describes each)."""
    cols: tuple = ('vel_um', 'speed_um', 'vpost_up', 'motion', 'pump_lp', 'nose_env')
    extra: tuple = ('vpost_lo', 'motion_inst', 'nose_f_spec')     # shown in the overview / correlation matrix; add to cols to
                                                   # run every analysis on them too


@dataclass
class EventCfg:
    """Behaviour bouts (``events``)."""
    loco_min_s: float = 1.0        # forward / pause / reverse bouts shorter than this are not counted as onsets
    move_col: str = 'motion'       # column that defines 'moving' bouts ('motion' = motion energy; 'vpost_up' = the
                                   # upper envelope of v_posture alone, the definition before 2026-11-16)
    move_pct: float = 50.0         # 'moving' = that column above this percentile of the recording
    merge_s: float = 2.0           # gaps shorter than this inside a bout of a continuous behaviour are filled ...
    min_s: float = 2.0             # ... and bouts shorter than this dropped
    pump_hi: float = 1.2           # pumping bout: rate above pump_hi x its median, until below pump_lo x median
    pump_lo: float = 0.8
    post_s: float = 20.0           # s after a bout onset over which the change in S is measured
    min_events: int = 5            # triggered averages / hazards need at least this many onsets


@dataclass
class AnCfg:
    """The 1-D analyses (``analyses``)."""
    max_lag_s: float = 60.0        # lag range of r(tau)
    n_shift: int = 300             # circular shifts for every null
    min_shift_s: float = 60.0
    n_bins: int = 10               # quantile bins of the binned trends
    pp_bins: int = 12              # bins per axis of the phase plane
    pp_min_count: int = 5          # volumes a phase-plane cell needs to be drawn
    cycle_bins: int = 16           # phase bins of the slow cycle
    taus: tuple = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0)   # s, leaky-integration time constants
    tau_show: tuple = (5.0, 30.0, 120.0)
    trig_pre_s: float = 30.0       # s before / after an event in triggered averages
    trig_post_s: float = 60.0
    baseline_s: tuple = (-15.0, -2.0)   # window (s from the event) subtracted in behaviour-aligned signal
    resp_s: tuple = (0.0, 20.0)    # window summarised as "the response"
    n_null: int = 300              # random-time event sets for the null bands
    hazard_horizon_s: float = 10.0  # "an onset follows within this long"
    hazard_bins: int = 6           # equal-count bins of dS/dt (or of S)
    hazard_horizons_s: tuple = (2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0)   # horizons of the hazard heat maps
    hazard_lag_max_s: float = 60.0  # the lag-resolved hazard runs from -this to +this ...
    hazard_lag_step_s: float = 5.0  # ... in windows this long
    hazard_joint_bins: int = 5     # equal-count bins per axis of the (S, dS/dt) hazard map
    hazard_phase_bins: int = 8     # equal-width phase bins when the hazard is binned by the slow-cycle phase
    rev_pre_s: float = 10.0        # a reversal that starts within this long BEFORE a fall counts as 'just before'
    n_perm: int = 500              # label permutations (falls with / without a reversal)
    coh_nw: float = 2.5            # multitaper time-bandwidth product of the coherence (2 nw - 1 tapers)
    coh_band_s: tuple = (10.0, 250.0)   # periods over which the coherence is reported
    alpha: float = 0.05


@dataclass
class ApCfg:
    """The A-P analyses (``ap``)."""
    coarse: bool = True            # 6.5 µm bins | native 1.08 µm bins
    support_frac: float = 0.8      # a position is used when finite in >= this fraction of the volumes
    max_lag_s: float = 30.0
    peak_win_s: float = 10.0       # the peak lag is searched within +- this
    deriv_s: float = 5.0           # Savitzky-Golay window of the d/dt version
    n_shift: int = 200
    min_shift_s: float = 60.0
    alpha: float = 0.05            # level of the map-wide threshold
    phase_bins: int = 16           # phase bins of the per-position slow cycle (12d)
    phase_min_count: int = 5       # volumes a (position, phase) cell needs to be drawn
    hazard_bins: int = 5           # equal-count bins of each position's own signal in the A-P hazard (12e)


@dataclass
class Config(_NoseConfig):
    env: EnvCfg = field(default_factory=EnvCfg)
    motion: MotionCfg = field(default_factory=MotionCfg)
    beh: BehCfg = field(default_factory=BehCfg)
    ev: EventCfg = field(default_factory=EventCfg)
    an: AnCfg = field(default_factory=AnCfg)
    ap: ApCfg = field(default_factory=ApCfg)

    SECTIONS = ('load', 'prep', 'detect', 'metrics', 'kin', 'nose', 'env', 'motion', 'beh', 'ev', 'an', 'ap', 'style')

    def table(self, sections=None):
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in (sections or self.SECTIONS)
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])
