"""Everything notebook 17 needs for one worm, on the volume clock (``d.D``) and at 20 Hz (``d.extra``).

``load(cfg)``:
    d = kinematics.data.load(cfg)          global1d Data + kinematic columns (cfg.kin: the notebook-16 stretch)
    kinematics.movement.add(d)             p_move, p_head, p_speed, p_all
    bends.add(d, ...)                      nose / head bending columns, p_nose, p_headbend
    attach_states(d)                       <model>_p<k> (occupancy 0-1 per volume) and <model>_state (majority)

``d.extra``:  'kin' (Kin, cfg.kin), 'bends' (20 Hz bending dict), 'st' (20 Hz states: t, <model>_state, <model>_post,
<model>_gmm), 'models' {name: model.Model}, 'feat_raw' (20 Hz DataFrame of raw features, when features.npz exists).
"""
from __future__ import annotations

import os

import numpy as np

from ..kinematics import data as KD, movement as MV
from . import bends as BD, features as FT, model as MD
from .config import Config


def attach_states(d, models=None) -> dict:
    """Join the per-volume state occupancies of every available model to ``d.D``."""
    kin = d.extra['kin']
    st = MD.load_states(d.name)
    if len(st['t']) != len(kin.t):
        raise ValueError(f'{d.name}: states cache has {len(st["t"])} frames, kinematics {len(kin.t)}: rerun '
                         'g5ht-analysis slurm states --chain')
    import pandas as pd
    V = pd.DataFrame(dict(t=kin.t_vol))
    j = KD.align(d.D, V, d.dt)
    M = {}
    for m in (models or MD.MODELS):
        if f'{m}_state' not in st or not os.path.exists(MD.model_path(m)):
            continue
        M[m] = MD.Model(m)
        occ, maj = MD.to_volumes(st[f'{m}_post'].astype(float), st[f'{m}_state'], kin.vol, kin.T,
                                 d.cfg.kin.min_valid_frac)
        jj = np.clip(j, 0, None)
        for k in range(M[m].k):
            d.D[f'{m}_p{k}'] = np.where(j >= 0, occ[jj, k], np.nan)
        d.D[f'{m}_state'] = np.where(j >= 0, maj[jj], -1)
    d.extra['st'] = st
    d.extra['models'] = M
    return M


def load(cfg: Config | None = None, states: bool = True, **load_overrides):
    cfg = Config() if cfg is None else cfg
    if load_overrides:
        cfg = cfg.with_(load=load_overrides)
    d = KD.load(cfg)
    MV.add(d)
    BD.add(d, BD.compute(d.extra['kin'], cfg))
    if os.path.exists(FT.path()):
        F = FT.Features()
        if d.name in F.worms:
            d.extra['feat_raw'] = F.raw(d.name)
    if states:
        attach_states(d)
    return d


def feat_kin(d):
    """The Kin computed on the feature stretch (feat.arc_um), cached in d.extra."""
    if 'kin_feat' not in d.extra:
        d.extra['kin_feat'] = KD.load_kin(d.name).compute(d.cfg.feat_cfg())
    return d.extra['kin_feat']


def rows_at(d, times) -> np.ndarray:
    """Row of d.D nearest to each time (s from the encounter); times outside the loaded window are dropped."""
    t = d.t
    times = np.asarray(times, float)
    times = times[(times >= t[0]) & (times <= t[-1])]
    j = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    return np.where(np.abs(t[j - 1] - times) <= np.abs(t[j] - times), j - 1, j).astype(int)


def window20(d) -> np.ndarray:
    """(N,) 20 Hz frames inside the loaded window."""
    t20 = d.extra['kin'].t
    return (t20 >= d.t[0]) & (t20 <= d.t[-1])


def status(names=None):
    import pandas as pd
    from ..common.registry import ALL
    rows = []
    for n in (names or list(ALL)):
        rows.append(dict(worm=n, group=ALL[n].group, kin_cache=os.path.exists(KD.kin_path(n)),
                         states=os.path.exists(MD.worm_path(n))))
    out = pd.DataFrame(rows).set_index('worm')
    out['ready'] = out.kin_cache & out.states
    return out
