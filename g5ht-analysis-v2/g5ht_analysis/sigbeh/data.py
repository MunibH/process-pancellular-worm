"""Load one recording with every behaviour column of notebook 19, and find the zigzag rises / falls of S.

``load(cfg)``
    nose.data.load(cfg)      S, dS, phase, velocity, speed, states, pumping (notebook 15 loader); v_post and the
                             20 Hz ``kin`` (notebook 16); the nose_* columns and the 20 Hz ``nose`` (notebook 18)
    + vel_um, speed_um       low-passed velocity / speed in µm/s (vel_lp, speed_lp x 1000)
    + vpost_up, vpost_lo     envelopes of v_posture (``envelope``)
    + motion, motion_inst    motion energy: posture change and translation combined (``motion``); also its two
                             normalised terms motion_post, motion_trans

``BEH`` describes every behaviour column: label (with unit), short name, colour, whether it is signed.
"""
from __future__ import annotations

import numpy as np

from . import envelope as EN, motion as MO
from .config import Config

UM = 1000.0
C_S = '#1b7837'
BEH = {
    'vel_um': dict(label='velocity (µm/s)', short='velocity', color='#252525', signed=True),
    'speed_um': dict(label='speed (µm/s)', short='speed', color='#2166ac', signed=False),
    'vpost_up': dict(label='v_posture, upper envelope (rad/s)', short='movement (v_posture envelope)', color='#01665e',
                     signed=False),
    'vpost_lo': dict(label='v_posture, lower envelope (rad/s)', short='v_posture lower envelope', color='#80cdc1',
                     signed=False),
    'vpost_range': dict(label='v_posture, upper − lower (rad/s)', short='v_posture swing', color='#35978f', signed=False),
    'v_post': dict(label='v_posture, volume mean (rad/s)', short='v_posture mean', color='#8c510a', signed=False),
    'motion': dict(label='motion energy', short='motion energy', color='#c51b7d', signed=False),
    'motion_inst': dict(label='motion energy, instantaneous', short='motion energy (instantaneous)',
                        color='#de77ae', signed=False),
    'motion_post': dict(label='posture term of the motion energy', short='motion: posture term', color='#01665e',
                        signed=False),
    'motion_trans': dict(label='translation term of the motion energy', short='motion: translation term',
                         color='#2166ac', signed=False),
    'pump_lp': dict(label='pumping (Hz)', short='pumping', color='#b2182b', signed=False),
    'nose_env': dict(label='nose bending amplitude (deg)', short='nose bending', color='#e6550d', signed=False),
    'nose_abs': dict(label='|nose angle| (deg)', short='|nose angle|', color='#fd8d3c', signed=False),
    'nose_speed': dict(label='nose bending speed (deg/s)', short='nose speed', color='#a63603', signed=False),
    'nose_f_spec': dict(label='nose bending frequency (Hz)', short='nose frequency', color='#7a0177', signed=False),
}


def info(col: str) -> dict:
    return BEH.get(col, dict(label=col, short=col, color='k', signed=False))


def load(cfg: Config | None = None, **load_overrides):
    """The notebook-15 ``Data`` with the kinematic, nose and envelope columns. Asserts the zigzag detector."""
    from ..nose import data as ND
    cfg = Config() if cfg is None else cfg
    if load_overrides:
        cfg = cfg.with_(load=load_overrides)
    if cfg.detect.method != 'zigzag':
        raise ValueError(f"detect.method is {cfg.detect.method!r}: this notebook uses the zigzag detector "
                         "(cfg.with_(detect=dict(method='zigzag')))")
    d = ND.load(cfg)
    d.cfg = cfg
    d.D['vel_um'] = d.D['vel_lp'] * UM
    d.D['speed_um'] = d.D['speed_lp'] * UM
    EN.add(d)
    MO.add(d)
    return d


def behaviours(d, cols=None, verbose: bool = True) -> list:
    """The behaviour columns that exist and are not empty in this recording (pumping is hand-labelled in only some)."""
    out = []
    for c in (cols or d.cfg.beh.cols):
        if c in d.D and np.isfinite(d.D[c]).sum() > 50 and np.nanstd(d.D[c]) > 0:
            out.append(c)
        elif verbose:
            print(f'{info(c)["short"]} ({c}): not available in {d.name}, skipped')
    return out


def signal_events(d) -> tuple:
    """(det, ev, kept): zigzag detection on S (global1d.excursions). det['extrema'] holds the peaks / troughs,
    ``ev`` every rise / fall with its metrics, ``kept`` the complete, long-enough ones used in summaries."""
    from ..global1d import excursions as X
    det, ev = X.run(d)
    return det, ev, X.kept(ev, d.cfg.metrics)


def extrema_rows(det, kind: str) -> np.ndarray:
    """Rows of d.D of the confirmed peaks ('peak') or troughs ('trough')."""
    e = det['extrema']
    e = e[(e['type'] == kind) & e['confirmed']]
    return e['i'].to_numpy(int)


def status(names=None):
    from ..nose import data as ND
    return ND.status(names)


EVENT_COLS = ('id', 'kind', 't0', 't1', 'duration_s', 'amp', 'snr', 'slope_max', 'dur_10_90', 't50', 'tau',
              'frac_forward', 'frac_pause', 'frac_reverse', 'vel_mean', 'n_rev_on', 'complete', 'short')


def signal_summary(ev, cfg):
    """Counts and median [IQR] of the rise / fall metrics (global1d.excursions.summary)."""
    from ..global1d import excursions as X
    return X.summary(ev, cfg.metrics)


def signal_table(ev):
    """The per-event table restricted to the columns worth reading (``EVENT_COLS``)."""
    return ev[[c for c in EVENT_COLS if c in ev]]
