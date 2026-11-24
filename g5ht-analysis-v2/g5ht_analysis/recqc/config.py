"""Every adjustable parameter of notebook 25 (recording quality control), in one place.

    from g5ht_analysis.recqc.config import Config
    cfg = Config().with_(load=dict(section='PREPROCESS'), check=dict(bad_frames_warn=0.2))
    cfg.table()

Sections
    load    which recordings, where decisions and caches live
    check   thresholds of the automatic checks (warn / fail)
    view    what the figures show
    style   figure size, colours, saving
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields


@dataclass
class LoadCfg:
    section: str = 'PREPROCESS'      # section of g5ht-processing/datasets.txt whose recordings are reviewed
    datasets: tuple = ()             # () = the whole section; else dataset names, worm names or nd2 paths
    registered_only: bool = False    # True: only recordings that are in worms.csv
    datasets_txt: str = ''           # '' = g5ht-processing/datasets.txt
    decision_dir: str = ''           # '' = <dataset>/qc/usable.json (the real decisions). A folder = a trial kept apart
    cache_dir: str = ''              # '' = cache/recqc
    recompute: bool = False          # True: rebuild QC caches that are up to date
    allow_v1: bool = True            # read old NIR files (velocity sign bug) too: speed and posture are unaffected,
                                     # and the velocity check then fails


@dataclass
class CheckCfg:
    # ---- signal (imaging)
    duration_fail_s: float = 120.0       # recording shorter than this: fail
    duration_warn_s: float = 300.0
    bad_frames_warn: float = 0.15        # fraction of volumes flagged bad
    bad_frames_fail: float = 0.40
    ap_valid_warn: float = 0.80          # fraction of the tissue's A-P columns that are valid (pooled product)
    ap_valid_fail: float = 0.50
    footprint_warn: float = 0.70         # fraction of the tissue's 2-D footprint that is valid (pooled product)
    zncc_bad_warn: float = 0.15          # fraction of volumes flagged bad for registration
    zncc_bad_fail: float = 0.30
    bleach_warn_pct: float = 30.0        # RFP lost to bleaching over the recording (%)
    bleach_fail_pct: float = 60.0
    dropped_warn: float = 0.01           # fraction of volumes never acquired
    null_ratio_warn: float = 5.0         # null region s.d. / its noise floor (pre-encounter); 1 = flat. Typical
                                         # recordings here are at 2 to 4
    posture_var_warn: float = 0.25       # fraction of signal variance explained by posture
    dynamic_range_warn: float = 3.0      # (99th - 1st percentile of S) / kymograph noise: below = little signal
    # ---- encounter
    post_warn_s: float = 120.0           # less than this recorded after the encounter
    pre_frames_warn: int = 20            # fewer good volumes than this before the encounter (baseline)
    suggestion_tol_s: float = 10.0       # hand label further than this from the automatic estimate
    # ---- locomotion
    vel_finite_warn: float = 0.90        # fraction of volumes with a velocity
    vel_finite_fail: float = 0.70
    unmapped_warn: float = 0.02          # fraction of volumes without NIR frames (sync)
    unmapped_fail: float = 0.20
    # ---- posture and nose
    spline_warn: float = 0.90            # fraction of NIR frames with a usable centreline
    spline_fail: float = 0.70
    nose_ok_warn: float = 0.80           # fraction of NIR frames passing the nose checks
    nose_ok_fail: float = 0.50
    kp_conf_warn: float = 0.90           # fraction of NIR frames with confident keypoints
    glitch_warn: float = 0.02            # fraction of v_posture samples clipped as tracking glitches
    # ---- pumping
    pump_cover_warn: float = 0.80        # fraction of volumes with a pumping rate


@dataclass
class ViewCfg:
    n_strip: int = 12                # z-projection snapshots across the recording
    strip_avg: int = 5               # volumes averaged per snapshot
    zoom_s: float = 40.0             # length of each 20 Hz close-up window
    n_zoom: int = 3                  # close-up windows (spread over the recording)
    smooth_s: float = 5.0            # smoothing of the thick behaviour lines (thin = per volume)
    gamma: float = 0.6               # anatomy images


@dataclass
class StyleCfg:
    preset: str = 'default'
    font: int = 10
    width: float = 15.0
    cmap_signal: str = 'RdBu_r'
    cmap_anat: str = 'gray'
    pct: float = 99.0                # colour limits = this percentile of |signal|
    save: bool = False               # True: figures/recqc/<dataset>/<name>.<fmt>
    formats: tuple = ('png',)


@dataclass
class Config:
    load: LoadCfg = field(default_factory=LoadCfg)
    check: CheckCfg = field(default_factory=CheckCfg)
    view: ViewCfg = field(default_factory=ViewCfg)
    style: StyleCfg = field(default_factory=StyleCfg)

    SECTIONS = ('load', 'check', 'view', 'style')

    def with_(self, **sections) -> 'Config':
        out = copy.deepcopy(self)
        for sec, kv in sections.items():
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
