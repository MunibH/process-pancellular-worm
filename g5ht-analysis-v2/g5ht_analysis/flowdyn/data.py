"""Loading one worm, the flow cache (``cache/flowdyn/<worm>_flow.npz``) and the zigzag rises / falls.

The flow *bundle* ``B`` every other module works on:

    name, group, dt, T, t (s from the food encounter), enc (frame or None)
    X (T, H, W) float32   smoothed (and, with flow.lowpass_hz, temporally low-passed) z-max ΔR/R₀, NaN outside the support
    support, mask (H, W)  support and eroded support; ok (T,) usable frames
    x_um (W,), y_um (H,)  A-P position (µm from the nose, posterior +) and D-V position
    s_lo, s_hi, noise, tau, lag_s, params
    u, uc                 centred / past-only field: dict(u_x, u_y (µm/s), cls, conf[, r2])
    D                     behaviour table on the volume clock (velocity, state, reversal, pumping, head_curv, ...)
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pandas as pd

from ..common import registry
from ..common.io import load_npz, save_npz
from ..common.paths import PROJECT_DIR, cache_dir
from ..spatial.spatiotemporal import ap_um
from . import estimate as E
from .config import PX_UM, Config

STUDY = 'flowdyn'
SIGNAL_SPEC = {'dRR0': ('dRR0_filtered', 'max'), 'dRR0_mean': ('dRR0_filtered', 'mean'), 'rfp': ('rfp', 'max'),
               'gfp': ('gfp', 'max')}


def flow_path(worm: str, signal: str = 'dRR0', cache: str | None = None) -> str:
    tag = '' if signal == 'dRR0' else f'_{signal}'
    return os.path.join(cache or cache_dir(STUDY), f'{worm}{tag}_flow.npz')


def git_hash() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=PROJECT_DIR, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return 'unknown'


# ----------------------------------------------------------------------------- raw fields
def load_fields(cfg: Config) -> dict:
    """Projection of one worm from its preprocessed recording, with the behaviour table on the volume clock.
    Uses common.recording.Recording (one worm per process). Returns dict(name, group, dt, t, enc, frame_ok,
    valid_n, S (T, H, W), D)."""
    from g5ht_processing.preproc.access import aligned_time

    from ..common.prepare import add_behaviour_columns
    from ..common.recording import Recording

    L = cfg.load
    w = registry.ALL[L.worm]
    R = Recording(w.nd2, tag=L.tag, raw=False)
    T = R.T
    kind, stat = SIGNAL_SPEC[L.signal]
    S = np.asarray(R.projections(kind)[(stat, True, 'z')][:T], np.float32)
    dt = float(np.nanmedian(np.diff(R.t_s[:T])))
    tr = R.traces()
    D = pd.DataFrame({'t': aligned_time(R.pp)[:T], 't_s': R.t_s[:T], 'frame_ok': R.frame_ok[:T]})
    for c, src in (('velocity', 'velocity'), ('speed', 'speed'), ('pumping', 'pumping'),
                   ('head_curv', 'posture_head_curv'), ('reversal', 'reversal')):
        D[c] = tr[src].to_numpy(float)[:T] if src in tr else np.full(T, np.nan)
    if 'speed' not in tr:
        D['speed'] = np.abs(D['velocity'])
    add_behaviour_columns(D, dt, D['head_curv'].to_numpy(float))
    return dict(name=L.worm, group=w.group, dt=dt, t=D['t'].to_numpy(float), enc=None if R.enc is None else int(R.enc),
                frame_ok=np.asarray(R.frame_ok[:T], bool), valid_n=R.valid.sum(0).astype(np.int16), S=S, D=D)


# ----------------------------------------------------------------------------- bundle
def axes_um(H: int, W: int) -> tuple:
    return ap_um(np.arange(W)), (np.arange(H) + 0.5) * PX_UM


def make_bundle(fields: dict, cfg: Config, log=print) -> dict:
    """Run the estimator on loaded fields (or any dict with S, dt, and optionally t, D, frame_ok, valid_n)."""
    S = fields['S']
    inp = E.prepare(S, fields['dt'], cfg.flow, valid_n=fields.get('valid_n'), frame_ok=fields.get('frame_ok'))
    est = E.estimate(inp, cfg.flow, causal=True, log=log)
    T, H, W = S.shape
    x_um, y_um = axes_um(H, W)
    t = np.asarray(fields['t'], float) if fields.get('t') is not None else np.arange(T) * fields['dt']
    D = fields.get('D')
    if D is None:
        D = pd.DataFrame({'t': t})
    c, k = est['centred'], est['causal']
    return dict(name=fields.get('name', 'synthetic'), group=fields.get('group', ''), dt=float(fields['dt']), T=T, t=t,
                enc=fields.get('enc'), X=inp['X'], support=inp['support'], mask=inp['mask'], ok=inp['ok'], x_um=x_um,
                y_um=y_um, s_lo=inp['s_lo'], s_hi=inp['s_hi'], noise=inp['noise'], tau=est['tau'], lag_s=est['lag_s'],
                params=cfg.flow_params(), git=git_hash(), D=D,
                u=dict(u_x=c['u_x'], u_y=c['u_y'], cls=c['cls'], conf=c['conf'], r2=c['r2']),
                uc=dict(u_x=k['u_x'], u_y=k['u_y'], cls=k['cls'], conf=k['conf']))


def save_flow(B: dict, path: str | None = None) -> str:
    """Write the bundle (fields as float16)."""
    path = path or flow_path(B['name'], B['params'].get('signal', 'dRR0'))
    out = dict(B)
    out['X'] = B['X'].astype(np.float16)
    for k in ('u', 'uc'):
        out[k] = {kk: (v.astype(np.float16) if v.dtype.kind == 'f' else v) for kk, v in B[k].items()}
    if out.get('enc') is None:
        out['enc'] = -1
    save_npz(out, path)
    return path


def load_flow(cfg: Config | str, path: str | None = None, check: bool = True) -> dict:
    """The cached bundle of ``cfg.load.worm`` (or a worm name). ``check``: its parameters must equal cfg.flow."""
    if isinstance(cfg, str):
        cfg = Config().with_(load=dict(worm=cfg))
    path = path or flow_path(cfg.load.worm, cfg.load.signal)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} missing: g5ht-analysis flowdyn --stage estimate --worm {cfg.load.worm}')
    B = load_npz(path)
    B['X'] = B['X'].astype(np.float32)
    for k in ('u', 'uc'):
        B[k] = {kk: (v.astype(np.float32) if v.dtype.kind == 'f' else v) for kk, v in B[k].items()}
    for k in ('support', 'mask', 'ok'):
        B[k] = B[k].astype(bool)
    B['enc'] = None if B.get('enc', -1) in (None, -1) else int(B['enc'])
    B['params'] = {k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in B['params'].items()}
    B['params'].setdefault('lowpass_hz', 0.0)              # caches written before the option existed: no low-pass
    B['params'].setdefault('lowpass_order', cfg.flow.lowpass_order)
    B['params'].setdefault('denoise', 'none')
    for k in ('denoise_px', 'denoise_s', 'denoise_floor_pct'):
        B['params'].setdefault(k, 0.0)
    if check:
        want = cfg.flow_params()
        bad = {k: (B['params'].get(k), v) for k, v in want.items() if not isinstance(v, str)
               and (B['params'].get(k) is None or not np.allclose(np.asarray(B['params'][k], float), np.asarray(v, float)))}
        for k in ('signal', 'denoise'):
            if B['params'].get(k) != want[k]:
                bad[k] = (B['params'].get(k), want[k])
        if bad:
            raise ValueError(f'{path} was computed with different parameters (cached, wanted): {bad}; re-run the '
                             'estimate stage or pass check=False')
    return B


def have_flow(cfg: Config) -> bool:
    return os.path.exists(flow_path(cfg.load.worm, cfg.load.signal))


# ----------------------------------------------------------------------------- events
def _g1_cfg(cfg: Config, source: str):
    from ..global1d.config import PRESETS, Config as G1
    ev = cfg.events
    det = dict(PRESETS['zigzag'], smooth_s=ev.smooth_s, prominence=ev.prominence, prom_mode=ev.prom_mode,
               min_dur_s=ev.min_dur_s)
    return G1().with_(load=dict(worm=cfg.load.worm, source=source, units=ev.units, tag=cfg.load.tag), detect=det)


def frames_of(t_flow: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Nearest flow-frame index of each time (s from the encounter)."""
    t_flow = np.asarray(t_flow, float)
    i = np.clip(np.searchsorted(t_flow, np.asarray(t, float)), 1, t_flow.size - 1)
    return np.where(np.abs(t_flow[i - 1] - t) <= np.abs(t_flow[i] - t), i - 1, i).astype(int)


def _finish_events(B: dict, det: dict, ev: pd.DataFrame, kept: pd.DataFrame) -> dict:
    ev = ev.copy()
    ev['f0'], ev['f1'] = frames_of(B['t'], ev['t0'].to_numpy(float)), frames_of(B['t'], ev['t1'].to_numpy(float))
    ev['used'] = ev['id'].isin(kept['id'])
    ex = det['extrema'].copy()
    ex['f'] = frames_of(B['t'], ex['t'].to_numpy(float))
    S = np.full(B['T'], np.nan)
    f = frames_of(B['t'], det['t'])
    S[f] = det['s']
    return dict(det=det, ev=ev, used=ev[ev['used']].reset_index(drop=True), extrema=ex, S=S, delta=det['delta'])


def events(B: dict, cfg: Config) -> dict:
    """Zigzag rises / falls of the global signal S, exactly as notebooks 15 / 19 find them (global1d.excursions on
    the cached S, post-encounter window), mapped onto the flow frames.

    Returns dict(det, ev (every event, with f0 / f1 = flow frames and ``used``), used (complete, long-enough events),
    extrema (peaks / troughs with flow frame ``f``), S (smoothed S on the flow frames, NaN outside the window))."""
    from ..global1d import data as Dm, excursions as Xc
    try:
        d = Dm.load(_g1_cfg(cfg, cfg.events.source))
    except FileNotFoundError:
        if cfg.events.source != 'cache':
            raise
        print(f"[flowdyn] no cache/worms/{cfg.load.worm}.npz: detecting events on the recording's global signal")
        d = Dm.load(_g1_cfg(cfg, 'recording'))
    det, ev = Xc.run(d)
    return _finish_events(B, det, ev, Xc.kept(ev, d.cfg.metrics))


def events_from_trace(B: dict, cfg: Config, y: np.ndarray | None = None) -> dict:
    """The same detector on a trace on the flow frames (default: the mean of X over the eroded support). For
    synthetic movies and recordings without a behaviour cache; no per-event metrics beyond the detector's."""
    from ..global1d import excursions as Xc
    from ..global1d.config import DetectCfg, MetricsCfg
    ev_ = cfg.events
    if y is None:
        y = global_trace(B)
    dc = DetectCfg(method='zigzag', smoother='savgol', smooth_s=ev_.smooth_s, prominence=ev_.prominence,
                   prom_mode=ev_.prom_mode, min_dur_s=ev_.min_dur_s)
    det = Xc.detect(np.asarray(y, float), B['dt'], dc, t=B['t'])
    ev = det['events']
    return _finish_events(B, det, ev, Xc.kept(ev, MetricsCfg()))


def global_trace(B: dict) -> np.ndarray:
    """Mean of X over the eroded support, per frame (NaN on unusable frames)."""
    with np.errstate(invalid='ignore'):
        g = np.nanmean(B['X'][:, B['mask']], axis=1)
    return np.where(B['ok'], g, np.nan)


def cycles(EV: dict) -> pd.DataFrame:
    """Rise → fall pairs sharing a peak (the fall starts where the rise ends), both used: one row per cycle with
    rise / fall ids and the frames f0 (rise start), fp (peak), f1 (fall end)."""
    ev = EV['used']
    r, f = ev[ev.kind == 'rise'], ev[ev.kind == 'fall']
    rows = []
    for _, a in r.iterrows():
        m = f[f['i0'] == a['i1']]
        if len(m):
            b = m.iloc[0]
            rows.append(dict(rise=a['id'], fall=b['id'], f0=int(a['f0']), fp=int(a['f1']), f1=int(b['f1']),
                             t0=a['t0'], tp=a['t1'], t1=b['t1'], rise_amp=a['amp'], fall_amp=b['amp']))
    return pd.DataFrame(rows)


def event_frames(B: dict, EV: dict) -> dict:
    """Frame indices of every trigger used by the event-triggered averages: zigzag rise / fall starts, peaks and
    troughs, the encounter, and behaviour transitions (reversal / forward on and off, pumping bouts, head bends)."""
    ev, ex = EV['used'], EV['extrema']
    out = {'rise': ev.loc[ev.kind == 'rise', 'f0'].to_numpy(int), 'fall': ev.loc[ev.kind == 'fall', 'f0'].to_numpy(int),
           'peak': ex.loc[(ex['type'] == 'peak') & ex['confirmed'], 'f'].to_numpy(int),
           'trough': ex.loc[(ex['type'] == 'trough') & ex['confirmed'], 'f'].to_numpy(int)}
    if B.get('enc') is not None:
        out['encounter'] = np.array([int(B['enc'])])
    D = B['D']
    post = np.asarray(B['t']) >= 0 if B.get('enc') is not None else np.ones(B['T'], bool)

    def onoff(mask):
        m = np.asarray(mask, bool)
        d = np.diff(m.astype(int))
        on, off = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
        return on[post[on]], off[post[off]]
    if 'state' in D:
        st = D['state'].to_numpy(float)
        out['reverse_on'], out['reverse_off'] = onoff(st == -1)
        out['forward_on'], out['forward_off'] = onoff(st == 1)
    if 'pumping' in D and np.isfinite(D['pumping']).sum() > 20:
        p = D['pumping'].to_numpy(float)
        thr = np.nanpercentile(p, 60)
        if np.isfinite(thr) and np.nanmax(p) > thr:
            out['pump_on'], _ = onoff(np.nan_to_num(p, nan=-np.inf) > thr)
    if 'head_curv_lp' in D and np.isfinite(D['head_curv_lp']).sum() > 20:
        from scipy.signal import find_peaks
        h = np.abs(np.nan_to_num(D['head_curv_lp'].to_numpy(float)))
        pk, _ = find_peaks(h, prominence=np.nanstd(h), distance=max(1, int(round(5 / B['dt']))))
        out['bend'] = pk[post[pk]]
    return {k: np.asarray(v, int) for k, v in out.items() if len(v)}
