"""Every adjustable parameter of notebook 22 (common A-P axis), in one place.

    from g5ht_analysis.apalign.config import Config
    cfg = Config().with_(load=dict(worms=('worm001', 'worm002')), kymo=dict(scale='worm_sd'))
    cfg.table()

Sections
    load    which worms, which kymograph, where the landmark files live
    map     how the reference points start and how the map continues beyond the outermost points
    kymo    the before / after kymograph comparison (time window, scaling, averaging)
    style   figure size, colours, saving
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields


@dataclass
class LoadCfg:
    reference: str = 'worm001'          # every other worm is mapped onto this worm's A-P axis
    worms: tuple = ()                   # () = every worm of worms.csv; else the names to use (reference is added)
    kymo: str = 'pooled_kymo_ap_t'      # product array (T, 166): 'pooled_kymo_ap_t' (photon-pooled, recommended) |
                                        # 'kymo_ap_t' (voxel mean) | 'pooled_kymo_ap_raw_t' (unfiltered)
    valid: str = 'pooled_ap_valid'      # product array (166,) bool: columns with enough valid voxels
    landmark_dir: str = ''              # '' = each dataset's own folder (<dataset>/landmarks/ap_landmarks.json).
                                        # A folder here = <folder>/<worm>_ap_landmarks.json (tests, trial labellings)
    recompute: bool = False             # True: rebuild cache/apalign/<worm>_anat.npz from the product


@dataclass
class MapCfg:
    # Points are numbered '1', '2', ... and are whatever the reference worm's file holds (add more in the tool).
    # Any point placed in both a worm and the reference is used for that worm's map.
    seed_from_pilot: bool = True        # reference without a saved file: start from its landmark-pilot points
                                        # (nose, pc_mc, mc, isthmus, grinder, phx_int -> points 1 .. 6); False = empty
    extrapolate: str = 'edge_slope'     # beyond the first / last shared landmark: 'edge_slope' (continue the
                                        # nearest segment's stretch) | 'unit' (no stretch, shift only) | 'nan'
    min_landmarks: int = 2              # a map needs at least this many landmarks shared with the reference


@dataclass
class KymoCfg:
    t_before_s: float = 60.0            # s before the encounter shown / averaged
    t_after_s: float = 480.0            # s after the encounter
    dt_s: float = 0.0                   # common time step; 0 = the median volume period of the worms used
    scale: str = 'none'                 # 'none' (product units, dR/R0) | 'worm_sd' (each worm / its own s.d.) |
                                        # 'demean' (each column minus its time mean, per worm)
    min_worms: int = 2                  # an average bin needs at least this many worms
    groups: tuple = ('g5ht', 'gfp')     # groups averaged separately
    exclude: tuple = ('ctrl001',)       # left out of the averages (72 s recording)
    require_encounter: bool = True      # True: worms without an encounter label are left out of the averages


@dataclass
class StyleCfg:
    preset: str = 'default'
    font: int = 10
    width: float = 15.0                 # inches, full-width figures
    cmap_signal: str = 'RdBu_r'
    cmap_rfp: str = 'magma'
    cmap_points: str = 'turbo'          # continuous colour map of the points (point 1 at one end, last at the other)
    pct: float = 98.0                   # colour limits = this percentile of |signal|
    save: bool = False                  # True: figures/apalign/<name>.<fmt>
    formats: tuple = ('png',)


@dataclass
class Config:
    load: LoadCfg = field(default_factory=LoadCfg)
    map: MapCfg = field(default_factory=MapCfg)
    kymo: KymoCfg = field(default_factory=KymoCfg)
    style: StyleCfg = field(default_factory=StyleCfg)

    SECTIONS = ('load', 'map', 'kymo', 'style')

    def with_(self, **sections) -> 'Config':
        """Copy with fields replaced: ``cfg.with_(kymo=dict(scale='worm_sd'))``."""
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
