"""Parameters of the behaviour-state study (notebook 17). Times in seconds, lengths in µm, angles in degrees."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..kinematics.config import Config as _KinConfig


@dataclass
class BendCfg:
    """Nose / head / body bending angles and bending events (``bends``)."""
    nose_um: tuple = (40.0, 80.0)      # µm from the nose of p1 and p2: nose angle = turn between p2->p1 and p1->nose
                                       # (Huang et al.: 25 skeleton points on a ~1 mm worm, ~40 µm apart)
    head_um: tuple = (110.0, 220.0)    # head angle: vertex at ~the grinder, second point as far again (the neck)
    body_um: tuple | None = None       # body angle (nose - middle - end); None = (feat.arc_um / 2, feat.arc_um)
    despike_frames: int = 5            # running median before anything else (single-frame centreline glitches)
    smooth_s: float = 0.15             # s, moving average of the angle before the extrema are found
    prom_k: float = 3.0                # an extremum counts when its prominence >= prom_k x the frame-jitter SD ...
    min_prom_deg: float | None = None  # ... or >= this fixed value (deg) when set
    alpha: float = 0.5                 # criterion 2: same-side swing counts when |SP - MP| > alpha * |SP|
    max_cycle_s: float = 6.0           # SP -> EP longer than this is not one bending movement
    win_s: float = 5.0                 # s, sliding window of the bending frequency
    deep_thr_deg: float = 90.0         # body angle above this ...
    deep_min_s: float = 0.5            # ... for at least this long = a deep bend (swt bending.ipynb detect_omega_bends)
    nose_source: str = 'd_nose'        # P(move_nose): 'd_nose' (|d b_nose/dt|, deg/s) | 'd_nose_rel' (b_nose with the
                                       # head angle regressed out)


@dataclass
class FeatCfg:
    """The 20 Hz features the classifiers see (``features``)."""
    arc_um: float = 600.0              # µm from the nose analysed (posture, curvature); needs its own pooled basis.
                                       # The visible length differs between recordings (median 620-900 µm): at 600
                                       # µm 94 % of frames are long enough on average, at 650 80 %, at 700 67 %
    n_modes: int = 4                   # eigenworm modes
    smooth_s: float = 0.25             # s, moving average of every feature
    env_s: float = 1.0                 # s, moving average of the sign-free magnitudes (|kappa|, |alpha_3|, ...):
                                       # about one undulation half-cycle, so they stop oscillating with the body wave
    curv_bin_um: float = 50.0          # curvature is averaged in bins of this length along the body
    signed: bool = False               # False: sign-free features only (wave amplitude, phase velocity, |kappa|):
                                       # a worm bending left and one bending right are the same behaviour.
                                       # True: also the raw eigenworm amplitudes, their derivatives and signed
                                       # curvature (states then also split by the phase of the body wave)
    use_dlc: bool = False              # add the DLC nose speed relative to the grinder (NaN when DLC is unsure)
    pca_var: float = 0.80              # the curvature block is reduced to the pooled PCs explaining this much (the
                                       # PCs beyond that did not differ between states: noise dimensions)
    clip: float = 6.0                  # standardised features are clipped at +- this (robust SDs)
    max_gap_s: float = 0.25            # invalid stretches up to this are bridged; longer ones split the sequence
    min_run_s: float = 2.0             # sequences shorter than this are not classified


@dataclass
class ModelCfg:
    """The classifiers (``model``): one Gaussian HMM per feature set, pooled over worms."""
    models: tuple = ('loco', 'head', 'nose', 'joint')   # locomotion / head / nose / everything in one
    k_range: tuple = (2, 3, 4, 5, 6, 7, 8, 10)  # numbers of states tried
    k_loco: int | None = None          # fixed number of states (None = chosen from the held-out likelihood)
    k_head: int | None = None
    k_nose: int | None = None
    k_joint: int | None = None
    k_max_auto: int = 6                # the automatic choice never goes above this (more states fit better and
                                       # better on 180 000 frames but stop being nameable)
    k_max_block: int = 4               # ... and the head / nose models (4 features each) never above this
    gain_min: float = 0.02             # automatic K: stop adding states when one more adds less than this fraction
                                       # of the total held-out gain (from the smallest to the largest K tried)
    min_seed_ari: float = 0.7          # ... and steps down until fits from different random starts agree at least
                                       # this well (adjusted Rand index; 1 = identical states): states that change
                                       # with the random start are not worth naming
    n_folds: int = 4                   # leave-worms-out folds of the held-out likelihood
    n_init: int = 4                    # restarts of the final fit (best likelihood kept; seed agreement = ARI of the
                                       # best fit with each of the others)
    n_init_cv: int = 2                 # restarts of each cross-validation fit
    n_iter: int = 60                   # EM iterations
    sticky: float = 100.0              # extra prior count on staying in the same state (0 = none)
    step: int = 2                      # fit on every step-th frame (10 Hz); decoding is always at 20 Hz
    min_bout_s: float = 1.0            # a bout = a run of one state lasting at least this (onsets for triggers)
    min_pre_s: float = 1.0             # ... not in that state for at least this before


@dataclass
class EvokeCfg:
    """States / bending against the signal (``evoke``, ``spatial``)."""
    min_events: int = 5                # triggered averages need at least this many onsets
    n_shift: int = 300                 # circular shifts of the labels for the nulls
    min_shift_s: float = 60.0
    trig_pre_s: float = 20.0           # s shown before / after an onset
    trig_post_s: float = 40.0
    baseline_s: float = 5.0            # s before the onset subtracted in behaviour-triggered signal averages
    n_null: int = 300                  # random-time triggers for the null bands
    post_s: tuple = (0.0, 20.0)        # window after the onset summarised as "the response"
    alpha: float = 0.05


@dataclass
class Config(_KinConfig):
    bend: BendCfg = field(default_factory=BendCfg)
    feat: FeatCfg = field(default_factory=FeatCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    evoke: EvokeCfg = field(default_factory=EvokeCfg)

    SECTIONS = _KinConfig.SECTIONS[:-3] + ('bend', 'feat', 'model', 'evoke') + _KinConfig.SECTIONS[-3:]

    def table(self):
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in self.SECTIONS
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])

    def feat_cfg(self) -> 'Config':
        """The same config with the kinematics computed on the feature stretch (feat.arc_um, feat.n_modes)."""
        return self.with_(kin=dict(arc_um=self.feat.arc_um, n_modes=self.feat.n_modes))
