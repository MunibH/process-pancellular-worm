"""Falls (and rises) of S against reversals: does every fall come with a reversal?

Plain words
    A FALL is the stretch of S from a confirmed peak to the next trough (zigzag detector); a RISE the opposite.
    A REVERSAL is a bout of the 'reversal' rule (D['rev'] == 1); its ONSET is its first volume.
    Every fall gets one class, the first that applies:
        during              a reversal starts inside the fall (between its peak and its trough)
        already reversing   the worm is in a reversal when the fall starts (it started before the peak)
        just before         a reversal started within an.rev_pre_s before the fall and has already ended
        none                none of the above: a fall WITHOUT a reversal
    Chance: long falls contain a reversal by duration alone. The reversal trace is shifted in time (circularly, by
    at least an.min_shift_s) and the falls classified again; that gives the fraction expected if reversals kept
    their own rhythm but ignored S.

    fall_table           one row per rise / fall with its class and the timing of the reversal
    fall_summary         per kind and class: fraction observed, chance (mean and 2.5-97.5 %), p
    reversal_location    the converse: where reversal onsets land (in falls / rises / outside) against time spent
    split_rows           rows of d.D to align on for 'with a reversal' / 'without a reversal'
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.signals import runs
from . import analyses as AN

CLASSES = ('during', 'already reversing', 'just before', 'none')
CLASS_COLORS = {'during': '#7f0000', 'already reversing': '#d7301f', 'just before': '#fc8d59', 'none': '#bdbdbd'}


def _onsets(rev: np.ndarray) -> np.ndarray:
    return np.array([a for a, _ in runs(np.asarray(rev, float) == 1)], int)


def _classify(rev: np.ndarray, i0: np.ndarray, i1: np.ndarray, pre: int) -> np.ndarray:
    """Class index (into CLASSES) of every event [i0, i1] for the reversal trace ``rev``."""
    on = np.zeros(len(rev) + 1)
    on[_onsets(rev)] = 1
    c = np.r_[0, np.cumsum(on[:-1])]
    cnt = lambda a, b: c[np.clip(b, 0, len(rev))] - c[np.clip(a, 0, len(rev))]      # noqa: E731  onsets in [a, b)
    during = cnt(i0, i1 + 1) > 0
    at = np.asarray(rev, float)[np.clip(i0, 0, len(rev) - 1)] == 1
    before = cnt(i0 - pre, i0) > 0
    return np.where(during, 0, np.where(at, 1, np.where(before, 2, 3)))


def fall_table(d, kept: pd.DataFrame, pre_s: float | None = None) -> pd.DataFrame:
    """One row per kept rise / fall: id, kind, i0, i1, t0, t1, duration_s, amp, and
    cls (see the module docstring), with_rev (cls != 'none'), n_rev_on (onsets inside), rev_at_start,
    t_first_rev (s from the start of the event to the next reversal onset, whenever it comes),
    t_prev_rev (s from the start back to the previous onset; negative), lat_frac (t_first_rev / duration when the
    onset is inside: 0 = at the peak, 1 = at the trough), frac_rev (fraction of the event spent reversing)."""
    dt = d.dt
    pre = int(round((d.cfg.an.rev_pre_s if pre_s is None else pre_s) / dt))
    rev = d.D['rev'].to_numpy(float)
    ons = _onsets(rev)
    i0, i1 = kept.i0.to_numpy(int), kept.i1.to_numpy(int)
    cls = _classify(rev, i0, i1, pre) if len(kept) else np.zeros(0, int)
    rows = []
    for e, k in zip(kept.itertuples(), cls):
        nxt, prv = ons[ons >= e.i0], ons[ons < e.i0]
        tf = (nxt[0] - e.i0) * dt if nxt.size else np.nan
        dur = (e.i1 - e.i0) * dt
        inside = ons[(ons >= e.i0) & (ons <= e.i1)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            fr = float(np.nanmean(rev[e.i0:e.i1 + 1] == 1))
        rows.append(dict(id=e.id, kind=e.kind, i0=e.i0, i1=e.i1, t0=e.t0, t1=e.t1, duration_s=dur, amp=e.amp,
                         cls=CLASSES[k], with_rev=bool(k != 3), n_rev_on=int(inside.size),
                         rev_at_start=bool(rev[e.i0] == 1), t_first_rev=tf,
                         t_prev_rev=(prv[-1] - e.i0) * dt if prv.size else np.nan,
                         lat_frac=tf / dur if inside.size and dur > 0 else np.nan, frac_rev=fr))
    return pd.DataFrame(rows, columns=['id', 'kind', 'i0', 'i1', 't0', 't1', 'duration_s', 'amp', 'cls', 'with_rev',
                                       'n_rev_on', 'rev_at_start', 't_first_rev', 't_prev_rev', 'lat_frac', 'frac_rev'])


def fall_summary(d, tab: pd.DataFrame, pre_s: float | None = None, seed: int = 0) -> pd.DataFrame:
    """Per kind (fall / rise) and class (the four classes, plus 'any reversal' = not 'none'): n events, the fraction
    observed, and the fraction expected by chance (reversal trace shifted in time: chance, chance_lo, chance_hi),
    with p = the fraction of shifts with at least as large a fraction ('none': at least as small)."""
    dt = d.dt
    pre = int(round((d.cfg.an.rev_pre_s if pre_s is None else pre_s) / dt))
    rev = d.D['rev'].to_numpy(float)
    sh = AN._shifts(d, seed)
    rows = []
    for kind in ('fall', 'rise'):
        b = tab[tab.kind == kind]
        if not len(b):
            continue
        i0, i1 = b.i0.to_numpy(int), b.i1.to_numpy(int)
        frac = lambda c: np.array([(c == j).mean() for j in range(4)] + [(c != 3).mean()])    # noqa: E731
        obs = frac(_classify(rev, i0, i1, pre))
        null = np.array([frac(_classify(np.roll(rev, s), i0, i1, pre)) for s in sh])
        for j, name in enumerate(CLASSES + ('any reversal',)):
            more = (null[:, j] <= obs[j]) if name == 'none' else (null[:, j] >= obs[j])
            rows.append(dict(kind=kind, cls=name, n_events=len(b), n=int(round(obs[j] * len(b))), frac=obs[j],
                             chance=float(null[:, j].mean()), chance_lo=float(np.percentile(null[:, j], 2.5)),
                             chance_hi=float(np.percentile(null[:, j], 97.5)),
                             p=float((1 + more.sum()) / (1 + len(null)))))
    return pd.DataFrame(rows)


def reversal_location(d, kept: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Where reversal onsets land: per place (in a fall / in a rise / outside both) the number and fraction of
    onsets, the fraction of the recording's time spent there, and the fraction of onsets expected when the onset
    train is shifted in time (chance_lo, chance_hi, p two-sided)."""
    n = len(d.D)
    where = np.zeros(n, int)
    for e in kept.itertuples():
        where[e.i0:e.i1 + 1] = 1 if e.kind == 'fall' else 2
    ons = _onsets(d.D['rev'].to_numpy(float))
    frac = lambda ix: np.array([(where[ix] == c).mean() if len(ix) else np.nan for c in (1, 2, 0)])   # noqa: E731
    obs = frac(ons)
    null = np.array([frac((ons + s) % n) for s in AN._shifts(d, seed)]) if len(ons) else np.full((1, 3), np.nan)
    rows = []
    for j, (name, c) in enumerate((('in a fall', 1), ('in a rise', 2), ('outside both', 0))):
        dev = np.abs(null[:, j] - np.nanmean(null[:, j]))
        rows.append(dict(where=name, n_onsets=int((where[ons] == c).sum()), frac_onsets=obs[j],
                         frac_time=float((where == c).mean()), chance_lo=float(np.nanpercentile(null[:, j], 2.5)),
                         chance_hi=float(np.nanpercentile(null[:, j], 97.5)),
                         p=float((1 + (dev >= abs(obs[j] - np.nanmean(null[:, j]))).sum()) / (1 + len(null)))
                         if len(ons) else np.nan))
    return pd.DataFrame(rows).set_index('where')


def split_rows(d, tab: pd.DataFrame, kept: pd.DataFrame | None = None, kind: str = 'fall', align: str = 'start') -> dict:
    """{'with a reversal': rows, 'without a reversal': rows} of d.D for the events of ``kind``.
    align='start': the event's first volume (the peak, for a fall); 't50': the volume where half of its amplitude
    is completed (needs ``kept``, the event table with the t50 column); 'end': its last volume."""
    b = tab[tab.kind == kind]
    if align == 'start':
        rows = b.i0.to_numpy(int)
    elif align == 'end':
        rows = b.i1.to_numpy(int)
    elif align == 't50':
        t50 = kept.set_index('id').t50.reindex(b.id).to_numpy(float)
        rows = np.where(np.isfinite(t50), b.i0.to_numpy(int) + np.round(np.nan_to_num(t50) / d.dt), b.i0).astype(int)
    else:
        raise ValueError("align: 'start' | 't50' | 'end'")
    w = b.with_rev.to_numpy(bool)
    return {'with a reversal': rows[w], 'without a reversal': rows[~w]}
