"""Every adjustable parameter of notebook 26 (results across worms), in one place.

    from g5ht_analysis.xworm.config import Config
    cfg = Config().with_(time=dict(t_before_s=120), baseline=dict(method='first'))
    cfg.table()

Sections
    load      which worms (group, notebook-25 decision), which signal (ratio / GFP / RFP), where files live
    time      the common time grid around the encounter
    filter    the extra low-pass against movement artifacts
    baseline  what "before any activation" means: each pixel is re-expressed relative to that level
    scale     optional per-worm scaling before averaging
    latency   the response-time analysis
    beh       signal vs behaviour after the encounter: phase, the common component, encoding (``behavior``)
    style     figure size, colours, saving
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields


@dataclass
class LoadCfg:
    groups: tuple = ('g5ht',)           # worms.csv groups used: 'g5ht' | 'gfp' | 'adft' | 'nsmt'
    worms: tuple = ()                   # () = every worm of those groups; else exactly these names
    exclude: tuple = ()                 # names left out whatever else is set
    use_decision: bool = True           # apply the notebook-25 "usable" decision (not-usable worms are dropped)
    aspects: tuple = ('signal', 'encounter')   # a usable worm with one of these aspects ticked off is dropped too
    include_unsure: bool = True         # keep worms decided "unsure" or not reviewed; they are flagged everywhere
    average_unsure: bool = True         # False: flagged worms are shown one by one but left out of the averages
    reference: str = 'worm001'          # the worm whose A-P axis / ring every worm is mapped onto
    signal: str = 'ratio'               # 'ratio': the product's green / red ratio signal (dR/R)
                                        # 'gfp':   the green channel alone (dG/G)       'rfp': the red channel alone
                                        # The channels need cache/xworm/<worm>_chan.npz (notebook 24, step xworm).
                                        # RFP does not report serotonin: what it shows is movement / focus.
    kymo: str = 'pooled_kymo_ap_t'      # product array (T, 166) of the A-P kymograph (signal = 'ratio')
    image: str = 'pooled_dRR0_filtered'  # product array (T, 66, 166) of the A-P x D-V maps
    project: str = 'mean'               # nerve-ring section: 'mean' | 'max' over the A-P band (as notebook 23)
    ap_landmark_dir: str = ''           # '' = each dataset's own folder; else notebook 22's files are read here
    nr_landmark_dir: str = ''           # the same for notebook 23's files
    nr_cache_dir: str = ''              # '' = cache/nralign
    chan_cache_dir: str = ''            # '' = cache/xworm (the single-channel files)


@dataclass
class TimeCfg:
    t_before_s: float = 0.0             # s before the encounter kept; 0 = as much as the longest worm has
    t_after_s: float = 480.0            # s after the encounter kept
    dt_s: float = 0.0                   # common time step; 0 = the median volume period of the worms used
    min_worms: int = 3                  # an average needs at least this many worms at that time (and place)


@dataclass
class FilterCfg:
    lowpass_hz: float = 0.05            # extra zero-phase low-pass (Butterworth) applied before anything else;
                                        # 0 = none. The product is already low-passed at 0.3 Hz; movement leaves
                                        # fluctuations at about 0.05 - 0.25 Hz (periods of 4 - 20 s) below that
    order: int = 4
    where: str = 'pre'                  # 'pre':   only the samples before the encounter are filtered. The response
                                        #          at the encounter keeps its timing and cannot leak backward
                                        # 'split': before and after the encounter, each filtered on its own
                                        # 'all':   the whole recording as one piece (a step at the encounter is
                                        #          then smeared a few seconds into the pre-encounter period)
    guard_s: float = 5.0                # 'pre' / 'split': the filtered pre-encounter piece ends this long before
                                        # the encounter (the response often starts a second or two before the
                                        # label; a low-pass would spread that start backward by ~1 / (2 x cutoff))
    channel_hz: float = 0.3             # low-pass given to the single channels so that they match the product's
                                        # ratio signal (0 = none)


@dataclass
class BaselineCfg:
    method: str = 'quiet'               # 'quiet': the quietest stretch before the encounter (see window_s, pct)
                                        # 'first': a fixed window after the recording start (first_s)
                                        # 'product': keep the product's dR/R0 as it is
    scope: str = 'pre'                  # 'quiet': where the quiet stretch may lie: 'pre' (before the encounter) |
                                        # 'all' (anywhere in the recording: for worms that are already active when
                                        # the recording starts and come down later)
    window_s: float = 20.0              # 'quiet': length of the stretches compared
    pct: float = 20.0                   # 'quiet': which stretch counts as quiet, as a percentile of the stretch
                                        # means (0 = the lowest, which follows brief dips; 20 = the 20th percentile)
    skip_start_s: float = 10.0          # the first seconds of a recording are never used (start-up flash)
    end_s: float = 0.0                  # stretches must end this many s before the encounter (0 = may touch it)
    first_s: tuple = (10.0, 40.0)       # 'first': window, s from the recording start
    windows: dict = field(default_factory=dict)   # by hand, overrides the method for those worms:
                                        # {'worm005': (-150, -100)} = s from the encounter
    per: str = 'worm'                   # 'worm': one quiet window per worm, found on its whole-head trace and
                                        #         used for all its pixels (unbiased for noisy pixels)
                                        # 'pixel': every pixel gets its own quiet stretch; noisy pixels then read
                                        #         high (the lowest of many noisy stretch means is too low)


@dataclass
class ScaleCfg:
    how: str = 'none'                   # 'none' (dR/R, quiet baseline) | 'worm_amp' (each worm / its own response
                                        # size: the amp_pct percentile of its A-P kymograph after the encounter)
    amp_pct: float = 95.0


@dataclass
class LatencyCfg:
    smooth_s: float = 3.0               # extra moving-average smoothing of each trace before timing (0 = none)
    post_s: tuple = (0.0, 120.0)        # window, s from the encounter, where the response size is measured
    top_pct: float = 90.0               # response size = this percentile of the trace in post_s
    pre_s: tuple = (-10.0, 0.0)         # "level reached at the encounter" = mean in this window
    fracs: tuple = (0.1, 0.5, 0.9)      # the crossing levels timed, as fractions of the response size
    k_sigma: float = 4.0                # a pixel "responds" when its response size exceeds k_sigma x its noise;
                                        # the same multiple of the noise is the "active" level before the encounter
    min_amp: float = 0.05               # ... and this absolute size (signal units)
    on_frac: float = 0.1                # "active" also needs this fraction of the pixel's own response size
    hold_s: float = 5.0                 # "first active" = the first time the pixel stays active this long
    search_from_s: float = -1e9         # first-active times are looked for from here (s from the encounter); the
                                        # default = the whole recording. Worms recorded longer before the encounter
                                        # have more time in which to be found active: set e.g. -60 to equalise
    noise: str = 'diff'                 # noise of a pixel, from its smoothed pre-encounter trace:
                                        # 'diff'     robust s.d. of the change over noise_lag_s (/ sqrt 2): blind to
                                        #            steps and slow ramps, so an early activation does not count as
                                        #            noise
                                        # 'pre_mad'  robust s.d. around the pre-encounter median (a worm that is
                                        #            active for much of that time gets a large "noise")
                                        # 'quiet_sd' s.d. inside the quiet window (few independent samples)
    noise_lag_s: float = 10.0           # 'diff': the lag
    bin_sec: int = 2                    # nerve-ring section pixels averaged per latency pixel, each way
    bin_ap: int = 3                     # A-P columns averaged per latency pixel (3 = 3.2 µm)
    bin_dv: int = 3                     # D-V rows averaged per latency pixel (A-P x D-V maps)
    min_frac_worms: float = 0.5         # pooled maps show a pixel when at least this fraction of the worms that
                                        # have data there respond


@dataclass
class BehCfg:
    cols: tuple = ('velocity', 'motion')    # behaviours related to the signal: 'velocity' (um/s, + = forward, low-
                                        # passed at vel_lowpass_hz) | 'motion' (motion energy of notebook 19 / 25,
                                        # 1 = the worm's 95th percentile in the analysed window) | 'speed' (um/s)
    t_from_s: float = 5.0               # sensor worms: the analysed window starts this long after the encounter
    t_to_s: float = 0.0                 # ... and ends here (0 = the end of the recording)
    ctrl_groups: tuple = ('gfp',)       # worms.csv groups run beside the sensor worms as controls (() = none)
    ctrl_skip_s: float = 10.0           # controls use their whole recording (they need no encounter) from here on
    min_window_s: float = 150.0         # a worm with a shorter window is listed but not analysed
    bin_um: float = 6.5                 # A-P positions: worm001's columns averaged into bins of about this size
    min_cycles: float = 2.0             # ... nor a worm whose window holds fewer whole-head slow cycles
    min_cover: float = 0.6              # a position needs data in this fraction of the window (long runs of
                                        # dropped volumes stay empty; phases are computed per unbroken stretch)
    max_gap_s: float = 5.0              # shorter gaps (dropped volumes) are interpolated
    vel_lowpass_hz: float = 0.2         # low-pass of the velocity (0 = none), as notebook 19
    band_s: tuple = (40.0, 250.0)       # phase = Hilbert phase of the signal band-passed to these periods (s)
    phase_bins: int = 16                # bins of the cycle
    min_count: int = 5                  # a phase bin needs this many volumes
    common: str = 'median'              # common component at each moment = 'median' or 'mean' over positions
                                        # (each divided by its own s.d.). The median ignores a signal that only
                                        # a minority of positions carry; with the mean such a local signal
                                        # leaks into the common component and comes back, sign reversed, at
                                        # every other position once the common component is removed
    loo: bool = True                    # common component of a position = mean of the OTHER positions (True) or
                                        # of all positions (False: a strong local signal then leaks into it)
    m_lags_s: tuple = (-20.0, 20.0)     # 'lag' stage: the common component may be shifted / filtered over this
    m_lag_step_s: float = 2.5           # range of delays, one free weight per step
    beh_lags_s: tuple = (-10.0, 40.0)   # encoding: behaviour up to this long after (-) / before (+) the signal
    beh_lag_step_s: float = 5.0
    beh_win_s: float = 5.0              # encoding: behaviour averaged over this window at each delay
    xcorr_s: float = 40.0               # lagged-correlation maps: delays shown, +-
    trig_s: tuple = (-20.0, 40.0)       # reversal-triggered maps: window around a reversal start
    trig_base_s: tuple = (-20.0, -10.0)  # ... and the stretch whose mean is subtracted from each event
    trig_free_s: float = 5.0            # a reversal start counts when the worm did not reverse for this long before
    n_shift: int = 200                  # circular time shifts of the behaviour = the chance level within a worm
    n_shift_fit: int = 20               # the same for the (slower) encoding fits
    min_shift_s: float = 60.0           # shifts are at least this long
    n_perm: int = 2000                  # across-worm tests (sign flips / random rotations)
    min_worms: int = 3                  # a pooled value needs this many worms


@dataclass
class OscCfg:
    # the slow cycles themselves (notebook section 14). The band (beh.band_s), the window, the worms and the A-P
    # positions are those of the ``beh`` section; this section only holds what is specific to the oscillations
    min_cover: float = 0.6              # a landmark region needs data in this fraction of the window
    max_gap_s: float = 5.0              # shorter gaps are interpolated (regions)
    periods_s: tuple = (15.0, 400.0)    # spectrum: periods shown (s) ...
    n_period: int = 60                  # ... on this many log-spaced values
    xcorr_s: float = 40.0               # cross-correlation between places: delays tried, +-
    xcorr_on: str = 'band'              # cross-correlation of the 'band'-passed signals or of the signals as
                                        # recorded ('raw': the slow drift after the encounter then dominates)
    n_sur: int = 100                    # made-up "random drift" signals per place = the chance level for
                                        # rhythmicity and band share (0 = no test)
    n_shift: int = 100                  # time shifts of one place against the other = chance level of the locking
    min_shift_s: float = 60.0
    min_peaks: int = 3                  # the cycle-length spread needs this many peaks
    n_perm: int = 2000                  # across-worm sign-flip test (delays between places)
    # single cycles (section 15): found as events on the smoothed trace, not with the band-pass
    cyc_from_s: float = -30.0           # the trace starts here (s from the encounter), so the first rise is whole
    cyc_lowpass_s: float = 20.0         # the trace is smoothed: faster wiggles than this period are removed
    cyc_min_prom: float = 0.15          # a peak must stand out by this fraction of the trace's 5th-95th pct range
    cyc_min_sep_s: float = 20.0         # ... and be this far from the next one
    cyc_foot: float = 0.1               # the first cycle starts where the encounter rise has done this fraction
    min_worms: int = 3


@dataclass
class StyleCfg:
    preset: str = 'default'
    font: int = 10
    width: float = 15.0                 # inches, full-width figures
    signed: bool = False                # False: the signal is drawn from 0 up (cmap_signal; values below the
                                        # quiet level share the colour of 0). True: symmetric about 0 (cmap_div)
    cmap_signal: str = 'magma'          # signal, 0 (dark) upward
    cmap_div: str = 'RdBu_r'            # signed signal (style.signed) and differences
    cmap_time: str = 'RdBu_r'           # times relative to the encounter: 0 in the middle, blue before, red after
    cmap_seq: str = 'viridis'           # durations (rise time)
    cmap_frac: str = 'magma'            # fraction of worms
    pct: float = 98.0                   # colour limits = this percentile of |signal|
    save: bool = False                  # True: figures/xworm/<name>.<fmt>
    formats: tuple = ('png',)


@dataclass
class Config:
    load: LoadCfg = field(default_factory=LoadCfg)
    time: TimeCfg = field(default_factory=TimeCfg)
    filter: FilterCfg = field(default_factory=FilterCfg)
    baseline: BaselineCfg = field(default_factory=BaselineCfg)
    scale: ScaleCfg = field(default_factory=ScaleCfg)
    latency: LatencyCfg = field(default_factory=LatencyCfg)
    beh: BehCfg = field(default_factory=BehCfg)
    osc: OscCfg = field(default_factory=OscCfg)
    style: StyleCfg = field(default_factory=StyleCfg)

    SECTIONS = ('load', 'time', 'filter', 'baseline', 'scale', 'latency', 'beh', 'osc', 'style')

    def with_(self, **sections) -> 'Config':
        """Copy with fields replaced: ``cfg.with_(baseline=dict(method='first'))``."""
        out = copy.deepcopy(self)
        for sec, kv in sections.items():
            if sec not in self.SECTIONS:
                raise KeyError(f'{sec} is not a section; one of {self.SECTIONS}')
            obj = getattr(out, sec)
            names = {f.name for f in fields(obj)}
            for k, v in kv.items():
                if k not in names:
                    raise KeyError(f'{sec}.{k} is not a parameter; one of {sorted(names)}')
                setattr(obj, k, v)
        return out

    def table(self, sections=None):
        import pandas as pd
        rows = [{'section': s, 'parameter': k, 'value': v} for s in (sections or self.SECTIONS)
                for k, v in asdict(getattr(self, s)).items()]
        return pd.DataFrame(rows).set_index(['section', 'parameter'])

    def ap_cfg(self):
        """The notebook-22 config that reads the matching A-P maps and D-V flips."""
        from ..apalign.config import Config as ApConfig
        return ApConfig().with_(load=dict(reference=self.load.reference, landmark_dir=self.load.ap_landmark_dir,
                                          kymo=self.load.kymo))

    def nr_cfg(self):
        """The notebook-23 config that reads the matching rings and signal sections."""
        from ..nralign.config import Config as NrConfig
        return NrConfig().with_(load=dict(reference=self.load.reference, landmark_dir=self.load.nr_landmark_dir,
                                          ap_landmark_dir=self.load.ap_landmark_dir,
                                          cache_dir=self.load.nr_cache_dir),
                                signal=dict(project=self.load.project))
