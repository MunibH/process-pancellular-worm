"""The per-worm behaviour table every study starts from (was the cache half of ``norm_decode.py``).

``build_cache(name)`` reads one recording (``Recording.traces()``), runs ``signal_behavior.prepare`` with ``PREP``
and stores the per-volume table, the A-P kymograph, the NIR body angles and the null-region trace in
``cache/worms/<name>.npz`` (same keys as the old ``norm_decode_cache/<name>.npz`` plus ``D_reversal`` when the
preprocessed output carries ``beh_reversal``). ``load_worm`` / ``load_all`` read it back and add the low-passed
behaviour columns (``add_behaviour_columns``).

Behaviour variables (all on the volume clock, fs ~ 1.9 Hz): ``vel_lp`` (velocity low-passed with a zero-phase
Butterworth), ``speed_lp`` = |vel_lp|, ``head_curv_lp`` and ``head_move`` = |d head_curv_lp/dt| (low-passed again).
Forward / pause / reverse states are recomputed from ``vel_lp`` (threshold PREP['v_thresh'] = 0.01 mm/s).
``pump_lp`` = pumping rate (Hz, onsets of ``nir/pumps.csv`` counted in a centred 2 s window, see
``Recording.pumping``) low-passed like velocity; it exists only for worms with a pumps.csv (NaN elsewhere), so it is
in ``BEHAVIOUR_VARS`` (correlation / phase readouts) but not in ``CORE_BEHAVIOUR_VARS`` (pooled decoding / encoding).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .paths import cache_dir
from .registry import ALL
from .signals import leaky_integral, lowpass, savgol
from .events import threshold_states

PREP = dict(signal="global_zmip", window="post", t_skip_s=30, smooth_s=20, v_thresh=0.01, band_s=(40, 250))
TAU_INT = 30.0                               # s, integration time of vel_int
TAU_SWEEP = (5.0, 10.0, 20.0, 40.0, 80.0)    # extra integration times for the decoding sweep (0 = vel_lp, 30 = vel_int)
LP_CUTOFF_HZ = {"velocity": 0.2, "head_curv": 0.5, "head_move": 0.2, "pumping": 0.2}
# measured for every worm: the pooled decoding / encoding fits run on these
CORE_BEHAVIOUR_VARS = {"vel_lp": "velocity", "speed_lp": "speed", "head_curv_lp": "head curvature",
                       "head_move": "head movement"}
# + variables only some worms have (NaN elsewhere): correlation and phase readouts skip worms without them
BEHAVIOUR_VARS = {**CORE_BEHAVIOUR_VARS, "pump_lp": "pumping"}
BEHAVIOUR_UNITS = {"vel_lp": "mm/s", "speed_lp": "mm/s", "head_curv_lp": "head curv. (a.u.)",
                   "head_move": "|d head curv./dt| (a.u./s)", "pump_lp": "pumps/s"}
D_COLS = ("t", "S", "S_s", "dS", "phase", "velocity", "vel_s", "speed", "state", "is_forward", "is_pause", "is_reverse")
SWEEP_TARGETS = tuple(f"vel_lt{int(t)}" for t in TAU_SWEEP)


def int_col(var: str) -> str:
    """Name of a variable's leaky integral over TAU_INT (velocity keeps its historical name vel_int)."""
    return "vel_int" if var == "vel_lp" else f"{var}_int"


def sweep_tau(target: str) -> float:
    """Integration time of a decoding target (vel_lp = 0)."""
    return 0.0 if target == "vel_lp" else TAU_INT if target == "vel_int" else float(target.replace("vel_lt", ""))


def by_group(worms: dict, group: str) -> list:
    return [n for n, W in worms.items() if W["group"] == group]


def worms_cache_dir() -> str:
    return cache_dir("worms")


# ----------------------------------------------------------------------------- cache (run in the Slurm job)
def build_cache(name: str, out_dir: str = None) -> str:
    """Per-volume tables of one worm in the post-encounter window of ``PREP``."""
    from ..behavior import signal_behavior as sb
    from .recording import Recording

    out_dir = out_dir or worms_cache_dir()
    w = ALL[name]
    S = Recording(w.nd2, tag="", raw=False)
    tr = S.traces()
    t_enc = float(S.t_s[S.enc]) if S.enc is not None else None
    D = sb.prepare(tr, t_enc=t_enc, **PREP)
    t = tr["t_s"].to_numpy(float) - (t_enc if t_enc is not None else 0.0)
    keep = t >= PREP["t_skip_s"] if t_enc is not None else np.ones(t.size, bool)
    assert keep.sum() == len(D), (keep.sum(), len(D))
    pp = S.pp
    with np.errstate(all="ignore"):
        kymo = np.asarray(pp.kymo_ap_t, np.float32)[: S.T][keep]
        ang = (np.asarray(pp.beh_posture_angles, np.float32)[: S.T][keep] if pp.has("beh_posture_angles")
               else np.full((keep.sum(), 100), np.nan, np.float32))
    null = tr["null_region_t"].to_numpy(float)[keep] if "null_region_t" in tr else np.full(keep.sum(), np.nan)
    head = tr["posture_head_curv"].to_numpy(float)[keep] if "posture_head_curv" in tr else np.full(keep.sum(), np.nan)
    extra = {"D_pumping": tr["pumping"].to_numpy(float)[keep] if "pumping" in tr else np.full(keep.sum(), np.nan),
             "pump_source": getattr(S, "pump_source", "none")}
    if "reversal" in tr:
        extra["D_reversal"] = tr["reversal"].to_numpy(float)[keep]
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(f, name=name, group=w.group, path=w.nd2, dt=D.attrs["dt"],
                        t_enc=np.nan if t_enc is None else t_enc, kymo=kymo, angles=ang, null_region=null,
                        head_curv=head, frame_ok=tr["frame_ok"].to_numpy(bool)[keep],
                        **{f"D_{c}": D[c].to_numpy(float) for c in D_COLS}, **extra)
    print(f"[cache] {name} ({w.group}) -> {f}: {len(D)} volumes, dt={D.attrs['dt']:.3f}s, kymo {kymo.shape}, "
          f"encounter={'none' if t_enc is None else f'{t_enc:.1f}s'}, pumping: {extra['pump_source']} "
          f"({int(np.isfinite(extra['D_pumping']).sum())} volumes)")
    return f


def load_worm(name: str, cache_dir_: str = None) -> dict:
    cache_dir_ = cache_dir_ or worms_cache_dir()
    z = np.load(os.path.join(cache_dir_, f"{name}.npz"), allow_pickle=False)
    D = pd.DataFrame({c: z[f"D_{c}"] for c in D_COLS})
    D.attrs["dt"] = float(z["dt"])
    head = z["head_curv"] if "head_curv" in z.files else np.full(len(D), np.nan)
    pump = z["D_pumping"] if "D_pumping" in z.files else None        # caches built before pumping: NaN
    add_behaviour_columns(D, float(z["dt"]), head, pumping=pump)
    if "D_reversal" in z.files:
        D["reversal"] = z["D_reversal"]
    return dict(name=name, group=str(z["group"]), path=str(z["path"]), dt=float(z["dt"]), t_enc=float(z["t_enc"]),
                D=D, kymo=z["kymo"].astype(float), angles=z["angles"].astype(float),
                null_region=z["null_region"].astype(float), frame_ok=z["frame_ok"],
                pump_source=str(z["pump_source"]) if "pump_source" in z.files else "none")


def load_all(names=None, cache_dir_: str = None) -> dict:
    """Every cached worm (sensor first). Missing caches are reported and skipped."""
    cache_dir_ = cache_dir_ or worms_cache_dir()
    out, missing = {}, []
    for n in (names or ALL):
        if os.path.exists(os.path.join(cache_dir_, f"{n}.npz")):
            out[n] = load_worm(n, cache_dir_)
        else:
            missing.append(n)
    if missing:
        print(f"[load_all] no cache for {missing} (g5ht-analysis normalization --stage cache not run or failed)")
    return out


def add_behaviour_columns(D: pd.DataFrame, dt: float, head_curv=None, pumping=None):
    """Low-passed behaviour variables (``BEHAVIOUR_VARS``), the states recomputed from vel_lp, vel_int
    (tau = TAU_INT) and the decoding sweep columns vel_lt<tau>. ``pumping`` (Hz per volume) None -> NaN."""
    D["vel_lp"] = lowpass(D["velocity"].to_numpy(float), dt, LP_CUTOFF_HZ["velocity"])
    D["speed_lp"] = np.abs(D["vel_lp"])
    hc = np.full(len(D), np.nan) if head_curv is None else np.asarray(head_curv, float)[: len(D)]
    D["head_curv"] = hc
    D["head_curv_lp"] = lowpass(hc, dt, LP_CUTOFF_HZ["head_curv"])
    d = savgol(D["head_curv_lp"].to_numpy(float), int(round(2.0 / dt)), dt, deriv=1)
    D["head_move"] = lowpass(np.abs(d), dt, LP_CUTOFF_HZ["head_move"])
    pu = np.full(len(D), np.nan) if pumping is None else np.asarray(pumping, float)[: len(D)]
    D["pumping"] = pu
    D["pump_lp"] = lowpass(pu, dt, LP_CUTOFF_HZ["pumping"])
    v = D["vel_lp"].to_numpy(float)
    st = threshold_states(v, PREP["v_thresh"])
    D["state"] = st
    for k, name in ((1, "forward"), (0, "pause"), (-1, "reverse")):
        D[f"is_{name}"] = np.where(np.isfinite(st), (st == k).astype(float), np.nan)
    for var in BEHAVIOUR_VARS:
        D[int_col(var)] = leaky_integral(D[var].to_numpy(float), dt, TAU_INT)
    for tau, c in zip(TAU_SWEEP, SWEEP_TARGETS):
        D[c] = leaky_integral(v, dt, tau)
