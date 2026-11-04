"""Locomotion states with persistence: forward / pause / reverse bouts stitched by hysteresis.

The original labels (``common.prepare.add_behaviour_columns``) threshold the low-passed velocity frame by frame
(|v| <= 0.01 mm/s = pause), which fragments reversals into short bouts separated by 'pause' flickers and calls most of
a recording pause. Here a state is ENTERED when the velocity meets a sustained criterion and it PERSISTS until another
state is entered:

    reverse  entered when v < -V_ON for at least D_ON s
    forward  entered when v > +V_ON for at least D_ON s
    pause    entered when |v| < V_PAUSE for at least D_PAUSE s

on the per-volume velocity (``'velocity'``; the frame-to-frame noise is ~0.0015 mm/s, far below V_ON). Brief dips
inside a bout do not end it; a bout ends only when the next state begins. Frames before the first onset are NaN.
The labelling itself lives in ``common.events`` (``hysteresis_states``); this module keeps the historical names,
the bout table, the reversal-onset hazard target (a reversal begins within HORIZON_S s, defined on frames not
reversing) and the QC figures (old vs new rasters, bout durations, the level around reversal onsets, the onset rate
against the level's rate of change).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import events as ev
from ..common.events import D_ON, D_PAUSE, HORIZON_S, V_ON, V_PAUSE  # noqa: F401  (re-exported constants)
from ..common.signals import runs as _runs, savgol as _savgol
from ..common.style import GROUP_COLORS, STATE_COLORS_QC as STATE_COLORS, STATE_NAMES  # noqa: F401


def label_states(v: np.ndarray, dt: float, v_on: float = V_ON, v_pause: float = V_PAUSE, d_on: float = D_ON,
                 d_pause: float = D_PAUSE) -> np.ndarray:
    """(T,) persistent state (+1 forward, 0 pause, -1 reverse; NaN before the first onset) = events.hysteresis_states."""
    return ev.hysteresis_states(v, dt, v_on, v_pause, d_on, d_pause)


def bouts(state: np.ndarray, dt: float, v: np.ndarray = None) -> pd.DataFrame:
    """One row per bout: state, onset / offset frame, onset time, duration (s), mean velocity."""
    return ev.bouts(state, dt, v)


def onset_within(state: np.ndarray, k: int, dt: float, horizon_s: float = HORIZON_S) -> np.ndarray:
    """1 if a bout of state ``k`` begins within the next ``horizon_s`` s, 0 otherwise; NaN while already in ``k``
    or where the state is undefined."""
    return ev.onset_within(state, k, dt, horizon_s)


def add_state_columns(T: pd.DataFrame, v: np.ndarray, dt: float) -> pd.DataFrame:
    """Adds state2, is_forward2 / is_pause2 / is_reverse2 (one-vs-rest, NaN where undefined), rev_onset10,
    fwd_onset10 to the behaviour table."""
    s = label_states(v, dt)
    T['state2'] = s
    for k, name in STATE_NAMES.items():
        T[f'is_{name}2'] = np.where(np.isfinite(s), (s == k).astype(float), np.nan)
    T['rev_onset10'] = onset_within(s, -1, dt)
    T['fwd_onset10'] = onset_within(s, 1, dt)
    return T


def occupancy_table(preps: dict) -> pd.DataFrame:
    """Per worm (new labels ``state2``): number and median duration of reverse bouts, forward / pause bout counts and
    the fraction of time in each state (was an inline cell of the state-decoding notebook)."""
    rows = []
    for n, P in preps.items():
        B = bouts(P['T']['state2'].to_numpy(float), P['dt'], P['T']['velocity'].to_numpy(float))
        s2 = P['T']['state2'].to_numpy(float)
        rows.append({'worm': n, 'group': P['group'], 'reverse bouts': int((B.state == -1).sum()),
                     'median reverse bout (s)': round(B[B.state == -1].duration_s.median(), 1),
                     'forward bouts': int((B.state == 1).sum()), 'pause bouts': int((B.state == 0).sum()),
                     'time reverse': round((s2 == -1).mean(), 2), 'time forward': round((s2 == 1).mean(), 2),
                     'time pause': round((s2 == 0).mean(), 2)})
    return pd.DataFrame(rows).set_index('worm')


# ----------------------------------------------------------------------------- figures
def fig_states_compare(preps: dict, names=('worm001', 'worm002', 'worm010'), figsize=(15, 9)):
    """Per worm: the per-volume velocity with the OLD frame-wise labels (top raster) and the NEW persistent labels
    (bottom raster); dotted lines = the entry thresholds."""
    import matplotlib.pyplot as plt
    names = [n for n in names if n in preps]
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False, sharex=False)
    for a, n in zip(ax[:, 0], names):
        P = preps[n]
        T = P['T']
        t = T['t'].to_numpy()
        v = T['velocity'].to_numpy(float) if 'velocity' in T else T['vel_lp'].to_numpy(float)
        vmax = np.nanpercentile(np.abs(v), 99)
        for k, c in STATE_COLORS.items():
            for s_, y0, y1 in ((T['state'].to_numpy(), 1.03, 1.13), (T['state2'].to_numpy(), -1.13, -1.03)):
                for i0, i1 in _runs(np.where(np.isfinite(s_), s_, 99) == k):
                    a.fill_between([t[i0], t[i1 - 1] + P['dt']], y0 * vmax, y1 * vmax, color=c, lw=0)
        a.plot(t, v, c='k', lw=0.7)
        a.axhline(0, c='k', lw=0.4)
        for y in (V_ON, -V_ON):
            a.axhline(y, c='0.5', lw=0.5, ls=':')
        a.set_ylim(-1.2 * vmax, 1.2 * vmax)
        a.text(t[0], 1.08 * vmax, ' old labels (frame-wise, low-passed velocity)', fontsize=7, va='center')
        a.text(t[0], -1.08 * vmax, ' new labels (sustained entry, persistent)', fontsize=7, va='center')
        a.set_ylabel('velocity (mm/s)', fontsize=8)
        a.set_title(n, fontsize=9, loc='left')
        a.set_xlim(t[0], t[-1])
    ax[-1, 0].set_xlabel('time (s)')
    fig.suptitle('locomotion states: frame-wise thresholding (old) vs stitched, persistent bouts (new); blue forward, grey pause, red reverse', fontsize=10)
    fig.tight_layout()
    return fig


def fig_bout_stats(preps: dict, figsize=(14, 3.8)):
    """Bout durations per state (old vs new labels), time share per state per worm, and number of reversal bouts."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    rows = []
    for n, P in preps.items():
        T = P['T']
        for lab, col in (('old', 'state'), ('new', 'state2')):
            B = bouts(T[col].to_numpy(float), P['dt'])
            for _, r in B.iterrows():
                rows.append({'worm': n, 'group': P['group'], 'labels': lab, 'state': r['name'], 'duration_s': r['duration_s']})
    B = pd.DataFrame(rows)
    bins = np.logspace(-0.3, 2.5, 25)
    for lab, ls in (('old', ':'), ('new', '-')):
        for k, name in STATE_NAMES.items():
            d = B[(B.labels == lab) & (B.state == name)].duration_s
            ax[0].hist(d, bins=bins, histtype='step', color=STATE_COLORS[k], ls=ls, label=f'{name} ({lab})')
    ax[0].set_xscale('log'); ax[0].set_xlabel('bout duration (s)'); ax[0].set_ylabel('bouts (all worms)'); ax[0].legend(fontsize=6, ncol=2)
    ax[0].set_title('bout durations: old (dotted) vs new (solid)', fontsize=9)
    names = list(preps)
    for i, n in enumerate(names):
        T = preps[n]['T']
        s = T['state2'].to_numpy(float)
        fr = [(s == k).sum() / np.isfinite(s).sum() for k in (1, 0, -1)]
        left = 0
        for k, f in zip((1, 0, -1), fr):
            ax[1].barh(i, f, left=left, color=STATE_COLORS[k]); left += f
    ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names, fontsize=7); ax[1].set_xlabel('fraction of time (new labels)')
    ax[1].set_title('time in each state', fontsize=9)
    nb_old = [len(bouts(preps[n]['T']['state'].to_numpy(float), preps[n]['dt']).query("state == -1")) for n in names]
    nb_new = [len(bouts(preps[n]['T']['state2'].to_numpy(float), preps[n]['dt']).query("state == -1")) for n in names]
    ax[2].scatter(nb_old, nb_new, c=[preps[n]['group'] == 'g5ht' and GROUP_COLORS['g5ht'] or GROUP_COLORS['gfp'] for n in names], s=20)
    for n, x, y in zip(names, nb_old, nb_new):
        ax[2].text(x, y, n, fontsize=6)
    m = max(nb_old + nb_new); ax[2].plot([0, m], [0, m], c='k', lw=0.5)
    ax[2].set_xlabel('reversal bouts, old labels'); ax[2].set_ylabel('reversal bouts, new labels'); ax[2].set_title('stitching reduces the bout count', fontsize=9)
    fig.tight_layout()
    return fig


def fig_level_at_reversal(preps: dict, seps: dict, figsize=(14, 4)):
    """The level m0 and its rate of change around reversal onsets (new labels), per worm thin / group mean thick;
    and the reversal-onset rate as a function of dm0/dt (binned over all sensor frames) against the GFP controls."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    rel = np.arange(-30, 31) * 1.0
    curves = {g: [] for g in ('g5ht', 'gfp')}
    dcurves = {g: [] for g in ('g5ht', 'gfp')}
    hz = {g: {'d': [], 'y': []} for g in ('g5ht', 'gfp')}
    for n, P in preps.items():
        dt = P['dt']; T = P['T']
        m0 = seps[n]['m0']; dm0 = _savgol(m0, int(round(5.0 / dt)), dt, deriv=1)
        s = T['state2'].to_numpy(float)
        ons = [o for o in np.flatnonzero(np.diff(np.r_[99, np.where(np.isfinite(s), s, 99)]) != 0) if np.isfinite(s[o]) and s[o] == -1 and o * dt > 30]
        k = np.round(rel / dt).astype(int)
        W, Wd = [], []
        for o in ons:
            idx = o + k
            if idx[0] >= 0 and idx[-1] < len(m0):
                W.append(m0[idx] - np.nanmean(m0[idx[rel < -5]])); Wd.append(dm0[idx])
        if W:
            curves[P['group']].append(np.nanmean(W, 0)); dcurves[P['group']].append(np.nanmean(Wd, 0))
        y = T['rev_onset10'].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(dm0)
        hz[P['group']]['d'].append(dm0[ok]); hz[P['group']]['y'].append(y[ok])
    col = GROUP_COLORS
    for g in ('g5ht', 'gfp'):
        for c in curves[g]:
            ax[0].plot(rel, c, c=col[g], lw=0.6, alpha=0.4)
        if curves[g]:
            ax[0].plot(rel, np.nanmean(curves[g], 0), c=col[g], lw=2.2, label=g)
            ax[1].plot(rel, np.nanmean(dcurves[g], 0), c=col[g], lw=2.2, label=g)
        d = np.concatenate(hz[g]['d']); y = np.concatenate(hz[g]['y'])
        edges = np.nanpercentile(d, np.linspace(0, 100, 9))
        cen = 0.5 * (edges[1:] + edges[:-1])
        rate = [y[(d >= edges[i]) & (d < edges[i + 1])].mean() for i in range(8)]
        ax[2].plot(cen, rate, 'o-', c=col[g], label=g)
    for a in ax[:2]:
        a.axvline(0, c='k', lw=0.5); a.axhline(0, c='k', lw=0.4); a.set_xlabel('time from reversal onset (s)')
    ax[0].set_ylabel('level m0 − baseline (pooled SD)'); ax[0].set_title('the level around reversal onsets (new labels)', fontsize=9); ax[0].legend(fontsize=7)
    ax[1].set_ylabel('dm0/dt (pooled SD / s)'); ax[1].set_title('its rate of change', fontsize=9)
    ax[2].axhline(0, c='k', lw=0.4); ax[2].set_xlabel('dm0/dt (pooled SD / s), octile bins'); ax[2].set_ylabel('P(reversal begins within 10 s)')
    ax[2].set_title('reversal onset rate vs the level\'s rate of change', fontsize=9); ax[2].legend(fontsize=7)
    fig.tight_layout()
    return fig
