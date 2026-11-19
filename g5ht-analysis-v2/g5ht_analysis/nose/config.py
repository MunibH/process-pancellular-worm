"""Every adjustable parameter of notebook 18 (nose bending), in one place. It extends ``kinematics.config.Config``.

    from g5ht_analysis.nose.config import Config
    cfg = Config().with_(load=dict(worm='worm001'), nose=dict(vertex_um=40.0, back_um=80.0), movie=dict(step=2))

Sections
    load, prep, kin, ...    see ``kinematics.config`` / ``global1d.config`` (loading, S, velocity, eigenworms)
    nose                    the nose bending angle, its quality control, amplitude and frequency  (``metrics``)
    movie                   movies of the bending                                                   (``movies``)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..kinematics.config import Config as _KinConfig


@dataclass
class NoseCfg:
    # ---- geometry: where the angle is measured (µm of centreline from the nose tip, index 0 of the spline)
    tip_um: float = 0.0            # front end of the nose segment (0 = the spline's nose point)
    vertex_um: float = 40.0        # the bend vertex. 40 / 80 µm match Huang et al. 2008 and states.bends (notebook 17)
    back_um: float = 80.0          # back end of the reference ("neck") segment
    fit: str = 'chord'             # how each segment's direction is measured: 'chord' (straight line between its two
                                   # end points, as notebook 17) | 'line' (least-squares line through every centreline
                                   # point of the segment: less sensitive to one misplaced point, slightly smaller
                                   # angles when the segment itself is curved)
    n_fit: int = 9                 # 'line': points sampled along each segment
    # ---- quality control (a frame failing any check is NaN)
    edge_px: float = 3.0           # the analysed stretch (0 .. back_um) must stay this far from the image border
    max_dlc_px: float = 25.0       # the spline nose must lie within this of the DLC nose (~32 µm). Catches head/tail
                                   # flips and heads cut short. 0 = off
    dlc_min_conf: float = 0.5      # DLC nose confidence below this = the DLC check is not applied to that frame
    require_dlc: bool = False      # True: frames without a confident DLC nose fail QC instead of passing it
    # ---- the signed angle time series
    despike_frames: int = 3        # running median (frames) removing single-frame centreline glitches; 0/1 = off
    smooth_s: float = 0.15         # s, centred moving average after despiking (0 = off). 0.15 s barely touches 3 Hz
    max_gap_s: float = 0.25        # s, invalid stretches up to this are bridged (linear); longer ones split the trace
    deriv_window_s: float = 0.3    # s, Savitzky-Golay window of the bending speed d angle / dt (order 3)
    # ---- amplitude and frequency
    band_hz: tuple = (0.15, 3.0)   # Hz, band-pass for the oscillation (removes slow posture drift and frame jitter)
    filt_order: int = 2            # Butterworth order (applied forwards and backwards: zero phase)
    env_min_deg: float = 5.0       # deg, the oscillation counts as "bending" where its envelope >= this; frequencies
                                   # are NaN elsewhere (a flat trace has no meaningful frequency)
    spec_win_s: float = 4.0        # s, sliding spectrum window (frequency resolution ~ 1 / win)
    spec_step_s: float = 0.25      # s, step between windows
    spec_min_valid: float = 0.9    # a window is used when at least this fraction of its frames is valid
    fmax_hz: float = 5.0           # Hz, spectrogram shown / searched up to this
    zc_win_s: float = 4.0          # s, sliding window of the zero-crossing frequency
    min_half_s: float = 0.1        # s, half-cycles (zero crossing to zero crossing) shorter than this are noise
    # ---- 20 Hz -> volume clock
    agg: str = 'mean'              # 'mean' | 'median'
    min_valid_frac: float = 0.5    # a volume is NaN when fewer of its frames than this are valid


@dataclass
class MovieCfg:
    step: int = 1                  # every step-th 20 Hz frame
    speedup: float = 1.0           # playback speed (1 = real time): fps = 20 / step * speedup
    crop_um: float = 180.0         # µm, side of the square head close-up (figures and movies; it follows the vertex)
    follow_s: float = 0.5          # s, the close-up centre is a running median of the vertex over this (less shake)
    trace_s: float = 20.0          # s of trace shown around the cursor in the scrolling panels
    dpi: int = 100
    show_full: bool = True         # small whole-frame view with the close-up box
    max_frames: int = 4000         # refuse longer movies (memory / time on the login node); raise it on purpose


@dataclass
class Config(_KinConfig):
    nose: NoseCfg = field(default_factory=NoseCfg)
    movie: MovieCfg = field(default_factory=MovieCfg)

    SECTIONS = ('load', 'prep', 'kin', 'nose', 'movie', 'move', 'cat', 'relate', 'xcorr', 'detect', 'metrics',
                'style')

    def table(self, sections=None):
        """Every parameter (or only those of ``sections``) as a (section, parameter) -> value table."""
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in (sections or self.SECTIONS)
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])
