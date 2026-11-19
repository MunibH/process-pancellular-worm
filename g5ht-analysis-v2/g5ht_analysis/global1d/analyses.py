"""The earlier 1-D global signal vs behaviour readouts, on one recording (``global1d.data.Data``).

Thin wrappers: the computations stay in the modules they came from, so this notebook and notebooks 00 / 03 / 07
cannot drift apart. ``Data.D`` already holds S in the chosen units, so the pooled modules get ``method='raw'``.

    from signal_behavior (notebook 00 §3b, 03 §7d)
        overview, phase_plane, cycle_tuning, state_phase, lag_correlations, regression
    from velocity_coupling / scale_metrics (notebook 03 §4–7)
        tau_sweep (corr(S, leaky integral of velocity) vs τ), integration (S next to LI_τ(v)), dsdt_tuning,
        movement_events (forward / reverse bouts: onset / offset responses), eta (onset-triggered S + shift null),
        gain (ΔS per SD of velocity vs lag), cached_encoding (the Slurm M1 / M2 encoding rows of this worm)
    from reversals (notebook 07 §3, §8, §9)
        reversal_triggered (S, dS/dt, velocity around reversal onsets), hazard_vs_slope (P(reversal onset within
        H s) by dS/dt with a shift null), phase_in_excursions (where in a rise / fall reversals begin; the
        decay_compare.reversal_phase analysis on any detector's events)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..behavior import signal_behavior as sb
from ..common.events import event_triggered as _stack
from ..common.signals import leaky_integral
from ..common.stats import circ_shifts


# ----------------------------------------------------------------------------- signal_behavior
def overview(data, **kw):
    return sb.overview(data.D, **kw)


def phase_plane(data, nbins: int = 12, min_count: int = 5, **kw):
    return sb.phase_plane(data.D, nbins=nbins, min_count=min_count, **kw)


def cycle_tuning(data, nbins: int = 16, n_shuffle: int = 500, **kw):
    return sb.cycle_tuning(data.D, nbins=nbins, n_shuffle=n_shuffle, **kw)


def state_phase(data, nbins: int = 16, n_boot: int = 500, **kw):
    return sb.state_phase_distribution(data.D, nbins=nbins, n_boot=n_boot, **kw)


def lag_correlations(data, max_lag_s: float = 60.0, n_shuffle: int = 300, **kw):
    return sb.lag_correlations(data.D, max_lag_s=max_lag_s, n_shuffle=n_shuffle, **kw)


def regression(data, lag_s: float = 0.0):
    return sb.regression_table(data.D, lag_s=lag_s)


# ----------------------------------------------------------------------------- velocity_coupling / scale_metrics
def tau_sweep(data, var: str = 'vel_lp', taus=None, n_shift: int = 200) -> pd.DataFrame:
    from ..behavior import velocity_coupling as vc
    return vc.tau_sweep(data.worms, taus=vc.TAUS if taus is None else taus, n_shift=n_shift, var=var)


def integration(data, tau: float = 30.0, var: str = 'vel_lp') -> pd.DataFrame:
    """t, S, LI_τ(var) and the least-squares fit S ≈ g·LI + c (for the overlay figure)."""
    D = data.D
    x = leaky_integral(D[var].to_numpy(float), data.dt, tau)
    y = D['S'].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    g, c = np.polyfit(x[ok], y[ok], 1) if ok.sum() > 10 else (np.nan, np.nan)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 10 else np.nan
    out = pd.DataFrame({'t': D['t'], 'S': y, 'LI': x, 'fit': g * x + c})
    out.attrs.update(tau=tau, var=var, gain=g, r=r)
    return out


def dsdt_tuning(data, var: str = 'vel_lp', deriv_s: float = 8.0) -> pd.DataFrame:
    from ..behavior import velocity_coupling as vc
    return vc.dsdt_tuning(data.worms, 'raw', deriv_s=deriv_s, var=var)


def movement_events(data, var: str = 'vel_lp'):
    """(event table, aligned windows) of velocity_coupling.event_table: every forward / reverse bout with
    on_resp (mean S 0…20 s after onset − mean −20…−5 s), off_resp, bout_change (S at offset − S at onset)."""
    from ..behavior import velocity_coupling as vc
    return vc.event_table(data.worms, 'raw', var=var)


def eta(data, n_shift: int = 500) -> tuple:
    """scale_metrics.eta_worm for reverse and forward onsets: (table, {event: (rel, mean trace)})."""
    from ..behavior import scale_metrics as sm
    T = sm.signal_table(data.W)
    rows, traces = [], {}
    for ev in sm.EVENTS:
        r, tr, rel = sm.eta_worm(T, ev, n_shift=n_shift)
        rows.append(r)
        traces[ev] = (rel, tr)
    return pd.DataFrame(rows).set_index('event'), traces


def gain(data, n_shift: int = 200) -> tuple:
    """(scale_metrics.gain_worm table, (lags, ΔS per SD of velocity at each lag))."""
    from ..behavior import scale_metrics as sm
    T = sm.signal_table(data.W)
    return pd.DataFrame(sm.gain_worm(T, n_shift=n_shift)), sm.slope_vs_lag(T)


def cached_encoding(data) -> pd.DataFrame | None:
    """This worm's rows of the Slurm encoding fits (cache/normalization/encoding*.csv), in ΔR/R; None if absent.
    These were fitted on the standard worm cache (post-encounter, global_zmip), whatever cfg.load says."""
    try:
        from ..behavior import scale_metrics as sm
        coup = sm.load_coupling()
    except Exception as e:  # noqa: BLE001
        print(f'[cached_encoding] no coupling cache ({e.__class__.__name__}): g5ht-analysis slurm normalization --chain')
        return None
    E = coup.get('enc_all', coup['enc'])
    E = E[E.worm == data.name]
    cols = [c for c in ('model', 'var', 'tau', 'gain', 'r', 'r2', 'frac_beh', 'sd_beh', 'sd_beh_null95', 'p_sd_beh', 'p')
            if c in E]
    return E[cols].reset_index(drop=True)


# ----------------------------------------------------------------------------- reversals
def reversal_triggered(data, half_s: float = 30.0, base=(-20.0, -5.0), ds: np.ndarray | None = None) -> dict:
    """S (baseline-subtracted over ``base``), dS/dt and vel_lp around every reversal onset (``data.D.rev``)."""
    D, dt = data.D, data.dt
    ons = data.rev_onsets
    h = int(round(half_s / dt))
    rel = np.arange(-h, h + 1) * dt
    W = _stack(D['S'].to_numpy(float), ons, h)
    b = (rel >= base[0]) & (rel <= base[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        W = W - np.nanmean(W[:, b], 1, keepdims=True)
    dS = D['dS'].to_numpy(float) if ds is None else ds
    return dict(rel=rel, S=W, dS=_stack(dS, ons, h), vel=_stack(D['vel_lp'].to_numpy(float), ons, h), onsets=ons,
                base=base)


def hazard_vs_slope(data, ds: np.ndarray | None = None, horizon_s: float = 10.0, nbins: int = 8,
                    n_shift: int = 300, min_shift_s: float = 60.0, seed: int = 0) -> pd.DataFrame:
    """P(a reversal begins within ``horizon_s`` | dS/dt bin), over frames when the worm is not reversing, with a
    null from the onset train circularly shifted (≥ ``min_shift_s``): mean and 95 % band per bin."""
    D, dt = data.D, data.dt
    d = D['dS'].to_numpy(float) if ds is None else np.asarray(ds, float)
    rev = D['rev'].to_numpy(float)
    T = len(D)
    h = int(round(horizon_s / dt))

    def label(ons):
        y = np.zeros(T)
        for o in ons:
            y[max(0, o - h):o] = 1
        return y

    ok = np.isfinite(d) & (rev == 0)
    edges = np.nanpercentile(d[ok], np.linspace(0, 100, nbins + 1))
    edges[-1] += 1e-12
    b = np.digitize(d, edges) - 1
    ons = data.rev_onsets

    def rate(y):
        return np.array([y[ok & (b == i)].mean() if (ok & (b == i)).sum() else np.nan for i in range(nbins)])

    obs = rate(label(ons))
    rng = np.random.default_rng(seed)
    null = np.array([rate(label((ons + s) % T)) for s in circ_shifts(T, dt, n_shift, min_shift_s, rng)]) \
        if ons.size else np.full((1, nbins), np.nan)
    return pd.DataFrame({'dS_lo': edges[:-1], 'dS_hi': edges[1:], 'dS_mid': 0.5 * (edges[:-1] + edges[1:]),
                         'n_frames': [int((ok & (b == i)).sum()) for i in range(nbins)], 'p_onset': obs,
                         'null_mean': np.nanmean(null, 0), 'null_lo': np.nanpercentile(null, 2.5, 0),
                         'null_hi': np.nanpercentile(null, 97.5, 0)})


PHASE_BINS = np.linspace(0, 1, 6)


def phase_trace(det: dict, ev: pd.DataFrame, kind: str = 'fall') -> np.ndarray:
    """Per frame: the fraction of the current ``kind`` excursion completed (0 at its start extremum, 1 at its end),
    NaN outside such excursions. Amplitude-based, on the detector's smoothed trace."""
    s = det['s']
    ph = np.full(s.size, np.nan)
    sg = 1 if kind == 'rise' else -1
    for r in ev[ev.kind == kind].itertuples():
        i0, i1 = int(r.i0), int(r.i1)
        if r.amp > 0:
            ph[i0:i1 + 1] = np.clip(sg * (s[i0:i1 + 1] - s[i0]) / r.amp, 0, 1)
    return ph


def phase_in_excursions(data, det: dict, ev: pd.DataFrame, kind: str = 'fall', bins=PHASE_BINS, n_shift: int = 300,
                        min_shift_s: float = 60.0, seed: int = 0) -> dict:
    """Where in a rise / fall do reversals begin? Onsets per phase bin, time spent per bin, onset rate per minute,
    and a shift null (onset train circularly shifted ≥ ``min_shift_s``) for the rate (= decay_compare.reversal_phase
    on any detector's events)."""
    T, dt = len(data.D), data.dt
    ph = phase_trace(det, ev, kind)
    nb = len(bins) - 1

    def counts(o):
        p = ph[o]
        return np.array([np.sum((p >= bins[i]) & ((p < bins[i + 1]) | ((i == nb - 1) & (p <= bins[i + 1]))))
                         for i in range(nb)])

    occ = counts(np.arange(T)) * dt
    ons = data.rev_onsets
    c = counts(ons) if ons.size else np.zeros(nb)
    rng = np.random.default_rng(seed)
    null = np.array([counts((ons + s) % T) for s in circ_shifts(T, dt, n_shift, min_shift_s, rng)]) \
        if ons.size else np.zeros((n_shift, nb))
    with np.errstate(invalid='ignore', divide='ignore'):
        rate, nrate = 60 * c / occ, 60 * null / occ[None]
    return dict(kind=kind, bins=bins, counts=c, occupancy_s=occ, rate_per_min=rate,
                null_mean=np.nanmean(nrate, 0), null_lo=np.nanpercentile(nrate, 2.5, 0),
                null_hi=np.nanpercentile(nrate, 97.5, 0), n_onsets=int(ons.size),
                n_inside=int(np.isfinite(ph[ons]).sum()) if ons.size else 0, frac_time=float(np.isfinite(ph).mean()))


def state_by_excursion(data, det: dict, ev: pd.DataFrame) -> pd.DataFrame:
    """Fraction of time forward / pause / reverse and reversal onsets per minute, inside rises, inside falls, and
    outside both (frames of kept and unkept events alike)."""
    D = data.D
    lab = np.full(len(D), 'outside', dtype=object)
    for r in ev.itertuples():
        lab[int(r.i0):int(r.i1) + 1] = r.kind
    st = D['state'].to_numpy(float)
    ons = np.zeros(len(D), bool)
    ons[data.rev_onsets] = True
    rows = []
    for k in ('rise', 'fall', 'outside'):
        m = (lab == k) & np.isfinite(st)
        n = m.sum()
        rows.append({'where': k, 'time (s)': round(n * data.dt, 1),
                     **{f'P({nm})': round(float((st[m] == v).mean()), 3) if n else np.nan
                        for v, nm in ((1, 'forward'), (0, 'pause'), (-1, 'reverse'))},
                     'reversal onsets / min': round(60 * ons[lab == k].sum() / max(n * data.dt, 1e-9), 2) if n else np.nan,
                     'mean vel_lp (µm/s)': round(1000 * float(np.nanmean(D['vel_lp'].to_numpy(float)[m])), 2) if n else np.nan})
    return pd.DataFrame(rows).set_index('where')

