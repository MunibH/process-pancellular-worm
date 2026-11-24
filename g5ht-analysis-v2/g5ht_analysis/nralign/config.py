"""Every adjustable parameter of notebook 23 (nerve-ring cross-section), in one place.

    from g5ht_analysis.nralign.config import Config
    cfg = Config().with_(signal=dict(project='max'))
    cfg.table()

Sections
    load     which worms, where the landmark files and caches live
    band     the A-P band that contains the nerve ring
    ring     the donut model and the (angle, radius) grid it is unrolled on
    signal   the signal sections: array, projection over the band, time windows, averaging
    style    figure size, colours, saving
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields


@dataclass
class LoadCfg:
    reference: str = 'worm001'          # every other worm's ring is mapped onto this worm's ring
    worms: tuple = ()                   # () = every worm of worms.csv; else the names to use (reference is added)
    landmark_dir: str = ''              # '' = each dataset's own folder (<dataset>/landmarks/nr_landmarks.json).
                                        # A folder here = <folder>/<worm>_nr_landmarks.json (tests, trial labellings).
    ap_landmark_dir: str = ''           # where notebook 22's files (A-P maps, D-V flips) are read from; '' = each
                                        # dataset's own folder
    cache_dir: str = ''                 # '' = cache/nralign/; else that folder (tests)
    recompute: bool = False             # True: rebuild cache/nralign/<worm>_xsec.npz even when it is up to date


@dataclass
class BandCfg:
    guess_px: tuple = (290.0, 330.0)    # starting band on the reference worm (native px), before you set it
    min_width_px: float = 3.0           # the two lines are never closer than this (3 native px = 1 product column)


@dataclass
class RingCfg:
    guess_r_in_um: float = 6.0          # starting inner radius on the reference worm, before you fit it
    guess_r_out_um: float = 14.0        # starting outer radius
    n_theta: int = 36                   # angle bins of the unrolled ring (10 degrees each)
    n_rho: int = 24                     # radius bins of the unrolled ring
    rho_max: float = 3.0                # normalised radius covered: 0 centre, 1 inner edge, 2 outer edge, 3 = one
                                        # outer radius beyond the outer edge (rho = 1 + r / r_outer out there)


@dataclass
class SignalCfg:
    array: str = 'dRR0_filtered'        # product array (T, 39, 66, 166) the sections are cut from
    project: str = 'mean'               # over the A-P band: 'mean' of the valid voxels (default; unbiased) | 'max'
                                        # (the anatomy images always use max)
    min_voxels: int = 2                 # a section pixel needs at least this many valid voxels along the band (pixels
                                        # at the rim of the valid tissue rest on one voxel and are noisy)
    t_before_s: float = 60.0            # s before the encounter kept
    t_after_s: float = 480.0            # s after the encounter kept
    pre_s: tuple = (-60.0, 0.0)         # "pre-encounter" window, s from the encounter
    post_s: tuple = (0.0, 480.0)        # "post-encounter" window
    dt_s: float = 0.0                   # common time step; 0 = the median volume period of the worms used
    scale: str = 'none'                 # 'none' (dR/R0) | 'worm_sd' (each worm / its own s.d.)
    min_worms: int = 2                  # an average pixel needs at least this many worms
    groups: tuple = ('g5ht', 'gfp')     # groups averaged separately
    exclude: tuple = ('ctrl001',)       # left out of the averages (72 s recording)
    require_encounter: bool = True      # True: worms without an encounter label are left out


@dataclass
class StyleCfg:
    preset: str = 'default'
    font: int = 10
    width: float = 15.0                 # inches, full-width figures
    cmap_signal: str = 'RdBu_r'
    cmap_anat: str = 'gray'
    c_inner: str = '#00d5ff'            # inner edge of the ring
    c_outer: str = '#ffb000'            # outer edge
    pct: float = 98.0                   # colour limits = this percentile of |signal|
    save: bool = False                  # True: figures/nralign/<name>.<fmt>
    formats: tuple = ('png',)


@dataclass
class Config:
    load: LoadCfg = field(default_factory=LoadCfg)
    band: BandCfg = field(default_factory=BandCfg)
    ring: RingCfg = field(default_factory=RingCfg)
    signal: SignalCfg = field(default_factory=SignalCfg)
    style: StyleCfg = field(default_factory=StyleCfg)

    SECTIONS = ('load', 'band', 'ring', 'signal', 'style')

    def with_(self, **sections) -> 'Config':
        """Copy with fields replaced: ``cfg.with_(signal=dict(project='max'))``."""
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

    def ap_cfg(self):
        """The notebook-22 config that reads the A-P maps / D-V flips matching this one."""
        from ..apalign.config import Config as ApConfig
        return ApConfig().with_(load=dict(reference=self.load.reference, landmark_dir=self.load.ap_landmark_dir))
