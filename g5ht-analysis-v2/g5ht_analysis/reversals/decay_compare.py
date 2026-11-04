"""Model-free tests of 'does the spatial pattern carry reversal information beyond the level?' built on DECAYS of
the level (used by ``notebooks/07_reversal_glm.ipynb``, section 8).

A decay = the onset of a run where the level's rate of change (5 s Savitzky-Golay derivative of m0) is below
DECAY_THR, starting while the worm is not reversing. Each decay is labelled by whether a reversal begins within
HORIZON_S ('reversal decay') or not ('other decay'). Around every decay we keep the full kymograph K_fluc, the
residual R (K_fluc minus what the level explains), the level and the velocity, from WIN[0] to WIN[-1] s, plus
per-event features (depth, delta level, pre-decay level, duration, position of the deepest fall, time to the next
reversal). The two groups are compared as triggered averages; the residual difference map is tested by permuting
the labels within each worm (family-wise contour, RMS p) and pooled over sensor worms as a mean z-map.

``triggered`` (reversal-triggered windows of a kymograph) lives here and is re-exported by ``figures`` so that the
two modules no longer import each other.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.signals import fill_short_gaps as _fill_short_gaps, runs as _runs, savgol as _savgol
from ..common.stats import auc
from ..spatial import space_info as si

DECAY_THR = -0.05     # pooled SD / s
HORIZON_S = 10.0      # s
WIN = np.arange(-10, 11) * 1.0
N_PERM = 1000
REL = np.arange(-30, 31) * 1.0                   # s around reversal onset for the triggered figures
ETA_BASE = (-20, -5)                             # s: baseline window removed from triggered kymographs


# ----------------------------------------------------------------------------- reversal-triggered windows
def triggered(P, rev, K=None, base=ETA_BASE):
    """(n, L, B) windows of K (default K_fluc) around reversal onsets, baseline-subtracted; and the onsets used."""
    dt = P['dt']
    K = P['K_fluc'] if K is None else K
    ons = np.array([a for a, b in _runs(rev == 1)])
    k = np.round(REL / dt).astype(int)
    W = []
    for o in ons:
        idx = o + k
        if idx[0] >= 0 and idx[-1] < len(K):
            w = K[idx]
            b = (REL >= base[0]) & (REL <= base[1])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                W.append(w - np.nanmean(w[b], 0, keepdims=True))
    return np.array(W) if W else np.empty((0, len(REL)) + K.shape[1:]), ons


# ----------------------------------------------------------------------------- decays
def decays_of(m0: np.ndarray, rev: np.ndarray, dt: float, thr: float = DECAY_THR, horizon_s: float = HORIZON_S) -> pd.DataFrame:
    """One row per decay that starts while not reversing: frame, label, depth (min dm0/dt), delta_level (fall of m0
    over the horizon), pre_level (m0 at onset), duration_s (run below threshold), t_to_rev (s to the next reversal
    onset, NaN if none within the horizon)."""
    dm = _savgol(_fill_short_gaps(m0, int(round(si.MAX_GAP_S / dt))), int(round(5.0 / dt)), dt, deriv=1)
    ons = np.array([a for a, b in _runs(rev == 1)])
    h = int(round(horizon_s / dt))
    rows = []
    for a, b in _runs(np.isfinite(dm) & (dm < thr)):
        if not np.isfinite(rev[a]) or rev[a] == 1:
            continue
        nxt = ons[(ons > a) & (ons <= a + h)]
        w = m0[a:min(len(m0), a + h)]
        rows.append({'frame': a, 'label': int(nxt.size > 0), 'depth': float(np.nanmin(dm[a:b])),
                     'delta_level': float(np.nanmin(w) - m0[a]) if np.isfinite(w).any() else np.nan,
                     'pre_level': float(m0[a]), 'duration_s': (b - a) * dt,
                     't_to_rev': float((nxt[0] - a) * dt) if nxt.size else np.nan})
    return pd.DataFrame(rows)


def windows(M: np.ndarray, frames, dt: float, win=WIN) -> np.ndarray:
    k = np.round(win / dt).astype(int)
    out = np.full((len(frames), len(win)) + M.shape[1:], np.nan)
    for i, f in enumerate(frames):
        idx = f + k
        ok = (idx >= 0) & (idx < len(M))
        out[i, ok] = M[idx[ok]]
    return out


def matched_decays(P: dict, sep: dict, rev: np.ndarray, n_perm: int = N_PERM, seed: int = 0) -> dict:
    """Per worm: the decay table with per-event features, single-event windows (K_fluc, R, level, velocity), group
    means, the residual difference map with its permutation null and z-map."""
    dt = P['dt']
    W = si.prep_worm(P, sep)
    D = decays_of(W['m0'], rev, dt)
    out = dict(decays=D, n1=int(D.label.sum()) if len(D) else 0, n0=int((D.label == 0).sum()) if len(D) else 0, win=WIN, x=P['x'], name=P['name'], group=P['group'],
               t=P['T']['t'].to_numpy(float), dt=dt)
    if len(D) == 0:
        return out
    fr = D.frame.to_numpy(); lab = D.label.to_numpy()
    v = P['T']['velocity'].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        WK, WR = windows(W['K'], fr, dt), windows(W['R'], fr, dt)
        WL, WV = windows(W['m0'][:, None], fr, dt)[:, :, 0], windows(v[:, None], fr, dt)[:, :, 0]
        post = WIN >= 0
        D['min_pos'] = [float(P['x'][int(np.nanargmin(np.nanmin(WK[i][post], 0)))]) if np.isfinite(WK[i][post]).any() else np.nan for i in range(len(D))]
        out.update(WK=WK.astype(np.float32), WR=WR.astype(np.float32), WL=WL, WV=WV, labels=lab)
        if out['n1'] < 3 or out['n0'] < 3:
            return out
        def diff(l):
            return np.nanmean(WR[l == 1], 0) - np.nanmean(WR[l == 0], 0)
        d0 = diff(lab)
        rng = np.random.default_rng(seed)
        null = np.array([diff(rng.permutation(lab)) for _ in range(n_perm)])
        sd = np.nanstd(null, 0)
        rms = lambda m: np.sqrt(np.nanmean(m ** 2))  # noqa: E731
        null_rms = np.array([rms(m) for m in null]); null_max = np.array([np.nanmax(np.abs(m)) for m in null])
        out.update(mean1_K=np.nanmean(WK[lab == 1], 0), mean0_K=np.nanmean(WK[lab == 0], 0),
                   mean1_R=np.nanmean(WR[lab == 1], 0), mean0_R=np.nanmean(WR[lab == 0], 0), diff_R=d0,
                   z_R=d0 / np.where(sd > 0, sd, np.nan), fwer95=np.nanpercentile(null_max, 95),
                   rms=rms(d0), rms_null95=np.nanpercentile(null_rms, 95), p_rms=float((1 + np.sum(null_rms >= rms(d0))) / (1 + n_perm)),
                   level1=np.nanmean(WL[lab == 1], 0), level0=np.nanmean(WL[lab == 0], 0),
                   vel1=np.nanmean(WV[lab == 1], 0), vel0=np.nanmean(WV[lab == 0], 0),
                   auc_depth=auc(lab.astype(float), -D.depth.to_numpy()), auc_delta=auc(lab.astype(float), -D.delta_level.to_numpy()))
    return out


def pooled_zmap(results: dict, names) -> dict:
    names = [n for n in names if 'z_R' in results[n]]
    if not names:
        return {}
    return dict(names=names, zmean=np.nanmean([results[n]['z_R'] for n in names], 0), n=len(names))


def pooled_null(results: dict, names, n_perm: int = 300, seed: int = 0) -> dict:
    """Family-wise null for the pooled z-map: labels permuted within every worm, z-maps recomputed with each worm's
    own null SD, averaged over worms, max |z| kept."""
    rng = np.random.default_rng(seed)
    pieces = []
    for n in names:
        r = results[n]
        if 'z_R' not in r:
            continue
        WR, lab = r['WR'].astype(float), r['labels']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            sd = np.nanstd(np.array([np.nanmean(WR[l == 1], 0) - np.nanmean(WR[l == 0], 0) for l in (rng.permutation(lab) for _ in range(200))]), 0)
        pieces.append((WR, lab, np.where(sd > 0, sd, np.nan)))
    if not pieces:
        return {}
    mx = []
    for _ in range(n_perm):
        zs = []
        for WR, lab, sd in pieces:
            l = rng.permutation(lab)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                zs.append((np.nanmean(WR[l == 1], 0) - np.nanmean(WR[l == 0], 0)) / sd)
        mx.append(np.nanmax(np.abs(np.nanmean(zs, 0))))
    return dict(fwer95=float(np.nanpercentile(mx, 95)), n_worms=len(pieces))


def event_table(results: dict, names) -> pd.DataFrame:
    """All decays of ``names`` with their features and worm / group."""
    rows = []
    for n in names:
        r = results[n]
        if len(r['decays']):
            rows.append(r['decays'].assign(worm=n, group=r['group']))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def decay_table(results: dict) -> pd.DataFrame:
    """Per worm: the two decay counts, the residual difference-map RMS, its permutation null 95 % and the p-value
    (was an inline cell of the reversal notebook)."""
    rows = [{'worm': n, 'decay → reversal': r['n1'], 'decay, no reversal': r['n0'], 'map RMS': round(r.get('rms', np.nan), 3),
             'RMS null 95%': round(r.get('rms_null95', np.nan), 3), 'p': round(r.get('p_rms', np.nan), 3)} for n, r in results.items()]
    return pd.DataFrame(rows).set_index('worm')


def triggered_residual(P: dict, sep: dict, rev: np.ndarray):
    W = si.prep_worm(P, sep)
    Wn, _ = triggered(P, rev, K=W['R'], base=(-30, 30))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(Wn, 0) if len(Wn) >= 3 else None


def latency_map(P: dict, rev: np.ndarray, search=(-10, 20)) -> np.ndarray:
    Wn, _ = triggered(P, rev)
    if len(Wn) < 3:
        return np.full(len(P['x']), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        M = np.nanmean(Wn, 0)
    rel = REL; sel = (rel >= search[0]) & (rel <= search[1])
    out = np.full(M.shape[1], np.nan)
    for b in range(M.shape[1]):
        m = M[sel, b]
        if np.isfinite(m).any() and np.nanmin(m) < -0.2:
            hit = np.flatnonzero(m <= 0.5 * np.nanmin(m)); out[b] = rel[sel][hit[0]]
    return out


# ----------------------------------------------------------------------------- phase of the fall
FALL_PROM = 0.5       # pooled SD: minimum prominence of a peak / trough of the smoothed level
FALL_MIN_S = 8.0      # s: minimum separation of extrema
PHASE_BINS = np.linspace(0, 1, 6)


def falls_of(m0: np.ndarray, dt: float, prom: float = FALL_PROM, min_s: float = FALL_MIN_S) -> pd.DataFrame:
    """Falls of the level: from each peak of the smoothed level (5 s Savitzky-Golay) to the next trough.
    Rows: peak, trough (frames), amp (pooled SD), duration_s."""
    from scipy.signal import find_peaks
    s = _savgol(_fill_short_gaps(m0, int(round(si.MAX_GAP_S / dt))), int(round(5.0 / dt)), dt)
    s = np.where(np.isfinite(s), s, np.nanmedian(s))
    d = int(round(min_s / dt))
    pk, _ = find_peaks(s, prominence=prom, distance=d)
    tr, _ = find_peaks(-s, prominence=prom, distance=d)
    rows = []
    for p in pk:
        nxt = tr[tr > p]
        if nxt.size:
            t = nxt[0]
            if not np.any((pk > p) & (pk < t)):
                rows.append({'peak': int(p), 'trough': int(t), 'amp': float(s[p] - s[t]), 'duration_s': (t - p) * dt})
    return pd.DataFrame(rows, columns=['peak', 'trough', 'amp', 'duration_s']), s


def phase_at(frames, falls: pd.DataFrame, s: np.ndarray) -> tuple:
    """Amplitude phase (fraction of the fall completed) and time phase of each frame inside a fall; NaN outside."""
    ph = np.full(len(frames), np.nan); pt = np.full(len(frames), np.nan)
    if not len(falls):
        return ph, pt
    for i, f in enumerate(frames):
        row = falls[(falls.peak <= f) & (falls.trough >= f)]
        if len(row):
            pk, tr = int(row.iloc[0].peak), int(row.iloc[0].trough)
            ph[i] = float(np.clip((s[pk] - s[f]) / (s[pk] - s[tr]), 0, 1)) if s[pk] > s[tr] else np.nan
            pt[i] = (f - pk) / max(tr - pk, 1)
    return ph, pt


def reversal_phase(m0: np.ndarray, rev: np.ndarray, dt: float, n_shift: int = 300, seed: int = 0, bins=PHASE_BINS) -> dict:
    """Where in a fall do reversals begin? Counts of reversal onsets per amplitude-phase bin, the time spent in each
    bin (occupancy), the onset rate per second of occupancy, and a shift null (onset train circularly shifted >= 60 s)
    for the rate per bin."""
    falls, s = falls_of(m0, dt)
    T = len(m0)
    all_ph, _ = phase_at(np.arange(T), falls, s)
    occ = np.array([np.sum((all_ph >= bins[i]) & (all_ph < bins[i + 1] + (1e-9 if i == len(bins) - 2 else 0))) * dt for i in range(len(bins) - 1)])
    ons = np.array([a for a, b in _runs(rev == 1)])
    def counts(o):
        ph = all_ph[o]
        return np.array([np.sum((ph >= bins[i]) & (ph < bins[i + 1] + (1e-9 if i == len(bins) - 2 else 0))) for i in range(len(bins) - 1)])
    c = counts(ons)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(60 / dt)))
    lo, hi = (k, T - k) if T - k > k else (1, T)       # a recording shorter than 2 min: any shift
    null = np.array([counts((ons + rng.integers(lo, hi)) % T) for _ in range(n_shift)]) if ons.size else np.zeros((n_shift, len(bins) - 1))
    with np.errstate(invalid='ignore', divide='ignore'):
        rate = c / occ; null_rate = null / occ[None]
    return dict(bins=bins, counts=c, occupancy_s=occ, rate=rate, null_counts=null, null_rate_mean=np.nanmean(null_rate, 0),
                null_rate_lo=np.nanpercentile(null_rate, 2.5, 0), null_rate_hi=np.nanpercentile(null_rate, 97.5, 0),
                n_onsets=int(ons.size), n_in_fall=int(np.isfinite(all_ph[ons]).sum()) if ons.size else 0, n_falls=len(falls),
                frac_time_in_fall=float(np.isfinite(all_ph).mean()))


def phase_rate_table(phases: dict) -> pd.DataFrame:
    """Per worm: falls, time in falls, reversal onsets (all / inside falls) and the onset rate per minute in each
    phase bin (was an inline cell of the reversal notebook)."""
    rows = [{'worm': n, 'falls': p['n_falls'], 'time in falls': round(p['frac_time_in_fall'], 2), 'reversal onsets': p['n_onsets'],
             'onsets inside falls': p['n_in_fall'],
             **{f'rate/min phase {p["bins"][i]:.1f}–{p["bins"][i + 1]:.1f}': round(p['rate'][i] * 60, 2) for i in range(len(p['bins']) - 1)}}
            for n, p in phases.items()]
    return pd.DataFrame(rows).set_index('worm')


def add_phase(results: dict, preps: dict, seps: dict) -> None:
    """Adds 'phase' (amplitude) and 'phase_t' (time) at the decay onset to every worm's decay table."""
    for n, r in results.items():
        if not len(r['decays']):
            continue
        W = si.prep_worm(preps[n], seps[n])
        falls, s = falls_of(W['m0'], preps[n]['dt'])
        ph, pt = phase_at(r['decays'].frame.to_numpy(), falls, s)
        r['decays']['phase'] = ph; r['decays']['phase_t'] = pt


def pooled_phase_test(phases: dict, names, late: float = 0.5) -> pd.DataFrame:
    """Pooled over worms: the share of reversal onsets (inside falls) in each phase bin and in the late half of the
    fall, against the shift null (same shift index summed over worms); two-sided p from the null's rank."""
    names = [n for n in names if phases[n]['n_in_fall'] > 0]
    C = np.sum([phases[n]['counts'] for n in names], 0).astype(float)
    N = np.sum([phases[n]['null_counts'] for n in names], 0).astype(float)
    O = np.sum([phases[n]['occupancy_s'] for n in names], 0)
    bins = phases[names[0]]['bins']; cen = 0.5 * (bins[1:] + bins[:-1])
    rows = []
    with np.errstate(invalid='ignore', divide='ignore'):
        f_obs = C / C.sum(); f_null = N / N.sum(1, keepdims=True)
        for i in range(len(cen)):
            p = 2 * min(np.mean(f_null[:, i] >= f_obs[i]), np.mean(f_null[:, i] <= f_obs[i]))
            rows.append({'phase bin': f'{bins[i]:.1f}–{bins[i + 1]:.1f}', 'onsets': int(C[i]), 'share of onsets': round(f_obs[i], 3),
                         'share of time': round(O[i] / O.sum(), 3), 'null share (mean)': round(np.nanmean(f_null[:, i]), 3), 'p (shift null)': round(min(1, p), 3)})
        lt = cen >= late
        fo = C[lt].sum() / C.sum(); fn = N[:, lt].sum(1) / N.sum(1)
        p = 2 * min(np.mean(fn >= fo), np.mean(fn <= fo))
        rows.append({'phase bin': f'late half (phase ≥ {late})', 'onsets': int(C[lt].sum()), 'share of onsets': round(fo, 3), 'share of time': round(O[lt].sum() / O.sum(), 3),
                     'null share (mean)': round(np.nanmean(fn), 3), 'p (shift null)': round(min(1, p), 3)})
    return pd.DataFrame(rows).set_index('phase bin')
