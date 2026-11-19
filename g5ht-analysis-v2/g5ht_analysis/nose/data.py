"""Load one recording for nose analyses: what is where, on which clock.

    from g5ht_analysis.nose import config as C, data as ND
    cfg = C.Config().with_(load=dict(worm='worm001'))
    d = ND.load(cfg)
    kin, nm = d.extra['kin'], d.extra['nose']

Three layers, from slow to fast
    d.D        per confocal volume (~1.9 Hz), post-encounter window of cfg.load: S (global 5-HT signal), velocity,
               state / rev (reversals), pump_lp (pumping), ... (``global1d.data``) + kinematics columns
               (``kinematics.data``) + nose_* columns (``Nose.volumes``). t = s from the encounter.
    kin        ``kinematics.data.Kin``, every 20 Hz NIR frame of the whole recording: splines (N, 101, 2) px as
               (row, col) with index 0 = nose, length_um, kp (DLC nose / metacorpus / grinder), stage, t (s from the
               encounter, confocal clock), t_nir (camera clock), vol (the confocal volume of each frame, -1 = none),
               images(idx) (raw NIR frames, read on demand from <dataset>.h5).
    nm         ``metrics.Nose``: the nose bending angle, amplitude and frequency per 20 Hz frame (same indices as kin).

Clocks: kin.t and d.D.t are both seconds from the food encounter on the confocal clock, so they can share an axis.
kin.vol maps a frame to its volume; ``frame_rows`` maps a frame to its row of d.D.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..kinematics import data as KD
from . import metrics as NM
from .config import Config


def load(cfg: Config | None = None, **load_overrides):
    """``kinematics.data.load`` (S, behaviour, 20 Hz kinematics) + the nose metrics in ``d.extra['nose']`` and
    their volume summaries joined to ``d.D``."""
    cfg = Config() if cfg is None else cfg
    if load_overrides:
        cfg = cfg.with_(load=load_overrides)
    d = KD.load(cfg)
    d.cfg = cfg
    nm = NM.compute(d.extra['kin'], cfg)
    attach(d, nm)
    return d


def attach(d, nm: NM.Nose):
    """Put ``nm`` in d.extra['nose'] and (re)join its volume summaries to d.D (re-run after recomputing)."""
    kin = d.extra['kin']
    V = nm.volumes(kin)
    j = KD.align(d.D, V, d.dt)
    for c in V.columns:
        if c != 't':
            d.D[c] = np.where(j >= 0, V[c].to_numpy(float)[np.clip(j, 0, None)], np.nan)
    d.extra['nose'] = nm
    return d


def frame_rows(d, kin) -> np.ndarray:
    """(N,) row of d.D for each 20 Hz frame (-1 = the frame's volume is outside d.D's window)."""
    V = pd.DataFrame({'t': kin.t_vol})
    jv = KD.align(V, d.D, d.dt)                    # volume -> row of D
    vol = np.asarray(kin.vol, int)
    return np.where(vol >= 0, jv[np.clip(vol, 0, None)], -1)


def at_frames(d, kin, col: str) -> np.ndarray:
    """(N,) the per-volume column ``col`` of d.D repeated on every 20 Hz frame of that volume (NaN outside)."""
    j = frame_rows(d, kin)
    v = d.D[col].to_numpy(float)
    return np.where(j >= 0, v[np.clip(j, 0, None)], np.nan)


def reversal_episodes(d, post_s: float = 30.0) -> pd.DataFrame:
    """One row per reversal (run of d.D.rev == 1): onset / offset (s from encounter), duration, the fraction of
    the next post_s s spent forward, and the nose amplitude / frequency / fraction bending in that window and in
    the post_s before the onset. Sorted by onset. Use it to pick the 'reverse -> forward + nose wiggle' examples."""
    from ..common.signals import runs
    D, nm = d.D, d.extra['nose']
    t = D.t.to_numpy(float)
    r = D['rev'].to_numpy(float) == 1
    fw = D['is_forward'].to_numpy(float) if 'is_forward' in D else np.full(len(D), np.nan)
    rows = []
    for a, b in runs(r):
        t_on, t_off = t[a], t[min(b, len(t) - 1)]
        after = (t > t_off) & (t <= t_off + post_s)
        w_after, w_before = nm.window(t_off, t_off + post_s), nm.window(t_on - post_s, t_on)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows.append(dict(t_on=t_on, t_off=t_off, dur_s=t_off - t_on,
                             fwd_after=float(np.nanmean(fw[after])) if after.any() else np.nan,
                             env_before=float(np.nanmedian(nm.env[w_before])) if w_before.any() else np.nan,
                             env_after=float(np.nanmedian(nm.env[w_after])) if w_after.any() else np.nan,
                             bend_after=float(np.mean(nm.bending[w_after])) if w_after.any() else np.nan,
                             f_after=float(np.nanmedian(nm.f_spec[w_after])) if w_after.any() else np.nan))
    return pd.DataFrame(rows)


def cache_path(name: str) -> str:
    from ..common.paths import cache_dir
    return os.path.join(cache_dir('nose'), f'{name}.npz')


def save(nm: NM.Nose, out: str | None = None) -> str:
    """cache/nose/<worm>.npz: the 20 Hz columns, QC, points, spectrogram and half-cycle table (+ the config)."""
    from dataclasses import asdict
    out = out or cache_path(nm.name)
    F = nm.frames()
    H = nm.halves
    np.savez_compressed(out, **{f'f_{c}': F[c].to_numpy() for c in F.columns},
                        **{f'qc_{c}': nm.qc[c].to_numpy() for c in nm.qc.columns},
                        pts=nm.pts.astype(np.float32), spec_t_idx=nm.spec['t_idx'], spec_f=nm.spec['f'],
                        spec_power=nm.spec['power'].astype(np.float32), spec_peak=nm.spec['peak'],
                        **{f'h_{c}': H[c].to_numpy() for c in H.columns},
                        cfg_nose=np.array(repr(asdict(nm.cfg.nose))))
    return out


def load_cached(name: str) -> dict:
    """The saved arrays of ``save`` as a dict of DataFrames / arrays (frames, qc, halves, spec, pts)."""
    z = np.load(cache_path(name), allow_pickle=False)
    pick = lambda p: pd.DataFrame({k[len(p):]: z[k] for k in z.files if k.startswith(p)})   # noqa: E731
    return dict(frames=pick('f_'), qc=pick('qc_'), halves=pick('h_'), pts=z['pts'],
                spec=dict(t_idx=z['spec_t_idx'], f=z['spec_f'], power=z['spec_power'], peak=z['spec_peak']),
                cfg_nose=str(z['cfg_nose']))


def status(names=None) -> pd.DataFrame:
    """``kinematics.data.status`` (what each worm has) + whether the NIR video and a nose cache exist."""
    st = KD.status(names)
    st['nose_cache'] = [os.path.exists(cache_path(n)) for n in st.index]
    return st
