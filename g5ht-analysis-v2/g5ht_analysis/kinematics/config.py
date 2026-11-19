"""Every adjustable parameter of notebook 16, in one place (extends ``global1d.config.Config``).

    from g5ht_analysis.kinematics.config import Config
    cfg = Config().with_(load=dict(worm='worm003'), kin=dict(n_modes=3), move=dict(smooth_s=2.0))

Sections (the global1d ones are reused unchanged)
    load, prep, detect, metrics, style    see ``global1d.config``
    kin      eigenworm basis, derivative, curvature            (``posture``)
    move     movement amounts P(move), P(move_head), P(speed), P(move_all)   (``movement``)
    cat      behaviour episodes used to check them (still, head only, slow reverse, ...)   (``catalog``)
    relate   correlation / lag / triggered averages with S      (``relate``)
    xcorr    A-P cross-correlation with S                       (``apxcorr``)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..global1d.config import Config as _G1Config


@dataclass
class KinCfg:
    arc_um: float = 500.0          # µm from the nose analysed: angles resampled at fixed µm (not at fractions of the
                                   # visible length, which jumps when the tail leaves the image); frames shorter than
                                   # this, or with this stretch touching the image edge, are invalid. 0 = NIR fractions
    edge_px: float = 3.0           # px, "touching the image edge"
    basis: str = 'pooled'          # 'pooled' (one PCA over every worm: modes mean the same in every worm) | 'own'
                                   # (a PCA of this recording's angles alone, same arc_um sampling)
    n_modes: int = 4               # eigenworm modes in v_posture (the pooled basis stores up to 8)
    despike_frames: int = 5        # running median (frames, 5 = 0.25 s) of alpha / head angles before d/dt: removes
                                   # single-frame centreline glitches (2-10 % of frames); 0 = off
    deriv: str = 'savgol'          # 'savgol' (local quadratic fit: smooths frame jitter) | 'gradient' (central difference)
    sg_window_s: float = 0.5       # s, Savitzky-Golay window of d alpha/dt (10 frames at 20 Hz)
    sg_order: int = 3              # 3 keeps undulation (0.2-1 Hz) amplitudes within ~1-2 % at 0.5 s; order 2 loses
                                   # 7 % at 0.5 Hz and 26 % at 1 Hz (posture.sg_gain)
    max_gap_s: float = 0.25        # s, invalid NIR stretches up to this are bridged (linear) before differentiating;
                                   # longer ones split the trace (no derivative across them)
    min_valid_frac: float = 0.5    # a volume's kinematics are NaN when < this fraction of its NIR frames is valid
    curv_region: tuple = (0.1, 0.9)   # fraction of the analysed stretch averaged in the curvature magnitude
    head_um: tuple = (0.0, 110.0)  # µm from the nose counted as head (head shape velocity): nose to ~grinder
    kp_min_conf: float = 0.5       # DLC keypoint confidence below which a frame's keypoint features are NaN
    agg: str = 'mean'              # 'mean' | 'median': 20 Hz -> volume clock


@dataclass
class MoveCfg:
    """P(move) / P(move_head) (``movement``): a movement metric rescaled to 0-1 (an amount, not a classifier)."""
    source: str = 'v_post'          # P(move): eigenworm posture velocity sqrt(sum (d alpha_i/dt)^2), rad/s
    head_source: str = 'head_vpost'  # P(move_head): 'head_vpost' (spline head shape velocity, rad/s) |
                                    # 'nose_rel_speed' (DLC nose speed relative to the grinder, µm/s)
    speed_source: str = 'k_speed'   # P(speed): NIR locomotion speed (metacorpus, lab frame, mm/s), volume mean
    combine: str = 'max'            # P(move_all) = 'max' of P(move) and P(speed) (either one moving counts) |
                                    # 'rms' = sqrt((P(move)^2 + P(speed)^2) / 2) (needs both to reach 1)
    scope: str = 'worm'             # 0 / 1 points from this worm's percentiles ('worm') or from every cached worm
    lo_pct: float = 5.0             # percentile mapped to 0 (the still / noise floor)
    hi_pct: float = 99.0            # percentile mapped to 1 (vigorous movement); values beyond are clipped
    log: bool = False               # rescale log10 values instead (spreads the low end; P no longer linear in rad/s)
    smooth_s: float = 1.0           # s, centred moving average before rescaling
    p_thr: float = 0.5              # movement bouts (triggered averages) = P above this ...
    min_bout_s: float = 3.0         # ... for >= this long, with as long below before (onsets) / after (offsets)


@dataclass
class CatCfg:
    """Behaviour episodes (``catalog``) defined from the RAW measures (speed, velocity, v_posture, head and body shape
    velocity; not from the P's), used to check that the P's are high / low where they should be."""
    lo_pct: float = 25.0           # 'low' = below this percentile of this worm's (smoothed) values
    hi_pct: float = 75.0           # 'high' = above this percentile
    top_pct: float = 90.0          # 'clearly moving' (coverage table, vigorous episodes)
    vel_thr: float | None = None   # mm/s, |velocity| above this has a direction; None = this worm's lo_pct percentile
                                   # of speed (its noise floor; these worms are slow: a fixed 10 µm/s leaves no slow
                                   # forward / reverse at all)
    smooth_s: float = 1.0          # s, moving average of the raw measures before thresholding
    min_s: float = 2.0             # s, an episode is a run of volumes meeting the definition for at least this
    min_kin_frac: float = 0.8      # ... with at least this fraction of valid NIR frames in each volume (for video)
    n_examples: int = 3            # longest episodes kept per category
    pad_s: float = 2.0             # s of context shown on each side in the episode figures / movies
    cov_thr: float = 0.2           # coverage: a P counts a volume as "moving" when >= this


@dataclass
class RelateCfg:
    max_lag_s: float = 30.0        # s, lag range of r(tau)
    n_shift: int = 300             # circular shifts for the null
    min_shift_s: float = 60.0      # s, smallest shift
    block_s: float = 60.0          # s, block length of the block bootstrap (keeps autocorrelation inside blocks)
    n_boot: int = 500
    n_bins: int = 10               # quantile bins of the binned-trend plots
    kernel_bw: float = 0.15        # kernel-smoother bandwidth, fraction of the x range
    trig_pre_s: float = 20.0       # s before an onset in triggered averages
    trig_post_s: float = 40.0
    baseline_s: float = 5.0        # s before the onset subtracted (0 = no baseline)
    n_null: int = 500              # random-time triggers for the null band


@dataclass
class XcorrCfg:
    reference: str = 'S'           # the 1-D trace correlated with every A-P bin: 'S' (global_zmip) | 'm0' (kymograph
                                   # mean) | 'm0_lbo' (kymograph mean without the bin itself: no self-correlation)
    coarse: bool = True            # 6.5 µm bins (spatiotemporal.coarsen) | native 1.08 µm bins
    support_frac: float = 0.8      # a bin is used when finite in >= this fraction of the frames
    deriv: bool = False            # correlate d/dt of both (removes slow co-drift, sharpens lags)
    deriv_s: float = 5.0           # s, Savitzky-Golay window of the derivative
    max_lag_s: float = 30.0
    peak_win_s: float = 10.0       # s, peak lag searched within +- this
    n_shift: int = 200
    min_shift_s: float = 60.0
    alpha: float = 0.05            # FWER level of the map-wide threshold
    picks_um: tuple = ()           # A-P positions (µm from the nose) of the example curves; () = 10 / 50 / 90 % of
                                   # the supported range (anterior / mid / posterior)


@dataclass
class Config(_G1Config):
    kin: KinCfg = field(default_factory=KinCfg)
    move: MoveCfg = field(default_factory=MoveCfg)
    cat: CatCfg = field(default_factory=CatCfg)
    relate: RelateCfg = field(default_factory=RelateCfg)
    xcorr: XcorrCfg = field(default_factory=XcorrCfg)

    SECTIONS = ('load', 'prep', 'kin', 'move', 'cat', 'relate', 'xcorr', 'detect', 'metrics', 'style')

    def table(self):
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in self.SECTIONS
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])
