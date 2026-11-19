"""Figures of notebook 17, part 2: behaviour states and bending against the global signal S and the A-P kymograph."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.style import GROUP_COLORS
from ..kinematics.figures import C_S, _plt
from . import evoke as EV, model as MD
from .figures import C_HEAD, C_NOSE, MODEL_TITLES, _save

METRIC_COLORS = {'p_all': 'k', 'p_move': '#b35806', 'p_speed': '#2166ac', 'p_head': '#7a0177', 'p_nose': C_NOSE,
                 'p_headbend': C_HEAD, 'nose_freq': C_NOSE, 'head_freq': C_HEAD, 'nose_amp': C_NOSE,
                 'head_amp': C_HEAD, 'deep': '#35978f'}


def color(d, col: str) -> str:
    for m, M in d.extra.get('models', {}).items():
        if col.startswith(f'{m}_p') and col[len(m) + 2:].isdigit():
            return M.colors[int(col[len(m) + 2:])]
    return METRIC_COLORS.get(col, 'k')


# ----------------------------------------------------------------------------- S by state
def signal_by_state(d, cfg, tabs: dict):
    """Per model: S and dS/dt while in each state minus the overall mean. Bars beyond the grey whiskers (95 % of
    time-shifted labels) are more than chance; * = shift p < 0.05."""
    plt = _plt()
    fig, ax = plt.subplots(2, len(tabs), figsize=(cfg.style.width, 6.2), squeeze=False)
    for j, (m, T) in enumerate(tabs.items()):
        M = d.extra['models'][m]
        for i, (c, yl) in enumerate((('S', f'S in state − mean S ({d.units})'), ('dS', 'dS/dt in state − mean (per s)'))):
            a = ax[i, j]
            a.bar(T.index, T[f'{c}_diff'], color=M.colors)
            a.errorbar(T.index, np.zeros(len(T)), T[f'{c}_null95'], fmt='none', ecolor='0.3', capsize=4, lw=1)
            for k, r in T.iterrows():
                if r[f'{c}_p'] < 0.05:
                    a.text(k, r[f'{c}_diff'], '*', ha='center', va='bottom' if r[f'{c}_diff'] > 0 else 'top', fontsize=12)
            a.axhline(0, color='k', lw=0.5)
            a.set_xticks(T.index, [f'{k}: {n}' for k, n in zip(T.index, T['name'])], rotation=25, ha='right', fontsize=7)
            a.set_ylabel(yl if j == 0 else '')
            if i == 0:
                a.set_title(MODEL_TITLES[m], fontsize=10)
    fig.suptitle(f'{d.name}: is the signal (top) or its rate of change (bottom) different while the worm is in a state? '
                 '(whiskers = chance)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'signal_by_state', cfg, d)


# ----------------------------------------------------------------------------- triggered averages
def triggered_grid(d, cfg, trs: dict, labels: dict | None = None, colors: dict | None = None, ylabel: str = '',
                   title: str = '', ncols: int = 4, name: str = 'triggered', zero_label: str = 'onset',
                   sharey: bool = True):
    """Small multiples of event-triggered averages (``relate.triggered`` dicts): mean ± SEM, grey = 95 % band of the
    mean over the same number of random times. Panels with fewer than evoke.min_events events are greyed out."""
    plt = _plt()
    keys = list(trs)
    n = len(keys)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(cfg.style.width, 2.6 * nrows + 0.6), squeeze=False, sharex=True,
                           sharey=sharey)
    for a in ax.ravel()[n:]:
        a.axis('off')
    for a, k in zip(ax.ravel(), keys):
        tr = trs[k]
        c = (colors or {}).get(k, 'k')
        few = tr['n'] < cfg.evoke.min_events
        a.fill_between(tr['t'], tr['null_lo'], tr['null_hi'], color='0.85', lw=0)
        if tr['n']:
            a.fill_between(tr['t'], tr['mean'] - tr['sem'], tr['mean'] + tr['sem'], color=c, alpha=0.25, lw=0)
            a.plot(tr['t'], tr['mean'], color=c if not few else '0.6', lw=1.5)
        a.axvline(0, color='k', lw=0.6, ls='--')
        a.axhline(0, color='k', lw=0.4)
        a.set_title(f'{(labels or {}).get(k, k)}\nn = {tr["n"]}' + (' (too few)' if few else ''), fontsize=8,
                    color=c if not few else '0.5')
    for a in ax[-1]:
        a.set_xlabel(f'time from {zero_label} (s)')
    for a in ax[:, 0]:
        a.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d)


def state_triggered_signal(d, cfg, m: str, col: str = 'S'):
    """S (or ``col``) around the onsets of every state of model m."""
    M = d.extra['models'][m]
    trs = EV.triggered_signal(d, EV.state_onsets(d, m), col)
    yl = {'S': f'ΔS from before the onset ({d.units})', 'dS': 'Δ dS/dt'}.get(col, col)
    return triggered_grid(d, cfg, trs, {k: f'{k}: {n}' for k, n in enumerate(M.names)},
                          dict(enumerate(M.colors)), yl,
                          f'{d.name}: {col} around the START of each of the {MODEL_TITLES[m]} (behaviour-triggered signal)',
                          name=f'state_triggered_{col}_{m}'), trs


def signal_triggered(d, cfg, ev: pd.DataFrame, cols: list, name: str = 'signal_triggered'):
    """Behaviour around the start of every rise (left) and fall (right) of S: one row per behaviour column. y = the
    probability of the state (or the amount) itself; grey = the same number of random times."""
    plt = _plt()
    res = {k: EV.signal_triggered(d, ev, cols, k) for k in ('rise', 'fall')}
    cols = [c for c in cols if c in res['rise']]
    fig, ax = plt.subplots(len(cols), 2, figsize=(cfg.style.width, 1.55 * len(cols) + 1.0), squeeze=False, sharex=True)
    for i, c in enumerate(cols):
        lo = min(np.nanmin(res[k][c]['null_lo']) for k in res)
        hi = max(np.nanmax(res[k][c]['null_hi']) for k in res)
        for j, k in enumerate(('rise', 'fall')):
            tr, a = res[k][c], ax[i, j]
            col = color(d, c)
            a.fill_between(tr['t'], tr['null_lo'], tr['null_hi'], color='0.85', lw=0)
            if tr['n']:
                a.fill_between(tr['t'], tr['mean'] - tr['sem'], tr['mean'] + tr['sem'], color=col, alpha=0.25, lw=0)
                a.plot(tr['t'], tr['mean'], color=col, lw=1.4)
                lo, hi = min(lo, np.nanmin(tr['mean'] - tr['sem'])), max(hi, np.nanmax(tr['mean'] + tr['sem']))
            a.axvline(0, color=cfg.style.rise_color if k == 'rise' else cfg.style.fall_color, lw=1.2)
            if i == 0:
                a.set_title(f'around the start of a {k.upper()} of S (n = {tr["n"]})', fontsize=9)
            if j == 0:
                a.set_ylabel(EV.label(d, c), fontsize=7, rotation=0, ha='right', va='center')
        for a in ax[i]:
            a.set_ylim(lo - 0.05 * (hi - lo + 1e-9), hi + 0.05 * (hi - lo + 1e-9))
    for a in ax[-1]:
        a.set_xlabel('time from the start of the rise / fall (s)')
    fig.suptitle(f'{d.name}: which behaviours come before and after the signal changes (signal-triggered behaviour)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d), res


def lag_curves(d, cfg, tabs: dict, ncols: int = 4, name: str = 'lags'):
    """r(tau) between S and each behaviour trace. tau > 0: the behaviour FOLLOWS the signal; tau < 0: it leads.
    Grey = pointwise 95 % band of time-shifted traces; dotted = map-wide threshold."""
    plt = _plt()
    keys = list(tabs)
    ncols = min(ncols, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(cfg.style.width, 2.5 * nrows + 0.6), squeeze=False, sharex=True,
                           sharey=True)
    for a in ax.ravel()[len(keys):]:
        a.axis('off')
    for a, k in zip(ax.ravel(), keys):
        T = tabs[k]
        a.fill_between(T.lag_s, T.null_lo, T.null_hi, color='0.85', lw=0)
        a.plot(T.lag_s, T.r, color=color(d, k), lw=1.5)
        for s in (-1, 1):
            a.axhline(s * T.attrs['fwer'], color='0.4', ls=':', lw=0.8)
        a.axvline(0, color='k', lw=0.5); a.axhline(0, color='k', lw=0.4)
        j = int(np.nanargmax(np.abs(T.r)))
        a.plot(T.lag_s.iloc[j], T.r.iloc[j], 'o', color='k', ms=4)
        a.set_title(f'{EV.label(d, k)}\npeak r = {T.r.iloc[j]:+.2f} at {T.lag_s.iloc[j]:+.0f} s', fontsize=8)
    for a in ax[-1]:
        a.set_xlabel('lag τ (s): behaviour after S →')
    for a in ax[:, 0]:
        a.set_ylabel('r(S(t), behaviour(t + τ))')
    fig.suptitle(f'{d.name}: who leads? cross-correlation of S with each behaviour', fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d)


def regress_bars(d, cfg, T: pd.DataFrame):
    """Cross-validated R^2 of dS/dt from each group of behaviour variables alone (light) and what each adds beyond
    all the others (dark)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(T) + 1.8))
    y = np.arange(len(T))
    ax.barh(y - 0.2, T.r2_alone, 0.38, color='#9ecae1', label='this group alone')
    ax.barh(y + 0.2, T.r2_unique, 0.38, color='#08519c', label='added beyond all the others (unique)')
    ax.axvline(T.attrs['r2_all'], color='r', lw=1.2, label=f'all groups together: {T.attrs["r2_all"]:.3f}')
    ax.axvline(0, color='k', lw=0.5)
    ax.set_yticks(y, [f'{g} ({n})' for g, n in zip(T.index, T.n_predictors)])
    ax.invert_yaxis()
    ax.set_xlabel(f'cross-validated R² of {T.attrs["target"]} (0 = no better than the mean; < 0 = worse)')
    ax.legend(fontsize=7)
    ax.set_title(f'{d.name}: how much of the signal\'s rate of change each kind of behaviour variable predicts',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, 'regress', cfg, d)


# ----------------------------------------------------------------------------- A-P
def kymo_profiles(d, cfg, pr: dict):
    """Mean kymograph value at every A-P position while in each state (one panel per state); grey = 95 % band of
    time-shifted labels, dotted = map-wide threshold."""
    plt = _plt()
    M = d.extra['models'][pr['model']]
    fig, ax = plt.subplots(1, M.k, figsize=(cfg.style.width, 3.2), sharey=True, squeeze=False)
    for k, a in enumerate(ax[0]):
        a.fill_between(pr['x'], pr['null_lo'][k], pr['null_hi'][k], color='0.85', lw=0)
        a.plot(pr['x'], pr['mean'][k], color=M.colors[k], lw=1.6)
        for s in (-1, 1):
            a.axhline(s * pr['fwer'], color='0.4', ls=':', lw=0.8)
        a.axhline(0, color='k', lw=0.4)
        a.set_title(f'{k}: {M.names[k]}', fontsize=8, color=M.colors[k])
        a.set_xlabel('µm from the nose\n(anterior → posterior)')
    ax[0, 0].set_ylabel('signal in state − its time mean\n(pooled SD)')
    fig.suptitle(f'{d.name}: where along the head the signal is higher / lower during each of the '
                 f'{MODEL_TITLES[pr["model"]]}', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'kymo_profiles_{pr["model"]}', cfg, d)


def _map(a, t, x, Mx, vmax, fwer=None, cmap='RdBu_r'):
    im = a.imshow(Mx, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax, origin='upper',
                  extent=[t[0], t[-1], x[-1], x[0]], interpolation='nearest')
    if fwer is not None and np.isfinite(fwer) and np.isfinite(Mx).any():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a.contour(t, x, np.abs(np.nan_to_num(Mx)), levels=[fwer], colors='k', linewidths=0.7)
    a.axvline(0, color='k', lw=0.6, ls='--')
    return im


def kymo_triggered(d, cfg, tks: dict, labels: dict | None = None, ncols: int = 4, name: str = 'kymo_triggered',
                   title: str | None = None):
    """Onset-triggered kymographs (``spatial.triggered_kymo`` dicts): x = time from the onset, y = position along the
    head (anterior at the top), colour = change from just before the onset. Black contour = beyond the map-wide
    threshold of random onset times."""
    plt = _plt()
    keys = [k for k in tks]
    ncols = min(ncols, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))
    fin = [np.nanmax(np.abs(tks[k]['mean'])) for k in keys if tks[k]['n'] >= cfg.evoke.min_events]
    vmax = float(np.nanpercentile(fin, 90)) if fin else 1.0
    fig, ax = plt.subplots(nrows, ncols, figsize=(cfg.style.width, 2.9 * nrows + 0.7), squeeze=False, sharex=True,
                           sharey=True, layout='constrained')
    for a in ax.ravel()[len(keys):]:
        a.axis('off')
    im = None
    for a, k in zip(ax.ravel(), keys):
        tk = tks[k]
        few = tk['n'] < cfg.evoke.min_events
        if tk['n']:
            im = _map(a, tk['t'], tk['x'], tk['mean'], vmax, None if few else tk['fwer'])
        a.set_title(f'{(labels or {}).get(k, k)}\nn = {tk["n"]}' + (' (too few)' if few else ''), fontsize=8)
    for a in ax[-1]:
        a.set_xlabel('time from onset (s)')
    for a in ax[:, 0]:
        a.set_ylabel('µm from the nose')
    if im is not None:
        fig.colorbar(im, ax=ax, shrink=0.7, label='change from before the onset (pooled SD)')
    fig.suptitle(title or f'{d.name}: the A-P signal around behaviour onsets (anterior at the top)', fontsize=10)
    return _save(fig, name, cfg, d)


def xcorr_maps(d, cfg, res: dict, ncols: int = 4, name: str = 'xcorr_maps'):
    """r(x, tau) of every A-P position with each behaviour trace. tau > 0: the position FOLLOWS the behaviour.
    Black contour = beyond the map-wide threshold; right of each map, nothing else: read the lag of the darkest
    band."""
    plt = _plt()
    keys = list(res)
    ncols = min(ncols, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))
    vmax = max(0.2, float(np.nanmax([np.nanpercentile(np.abs(res[k]['r']), 99) for k in keys])))
    fig, ax = plt.subplots(nrows, ncols, figsize=(cfg.style.width, 2.9 * nrows + 0.7), squeeze=False, sharex=True,
                           sharey=True, layout='constrained')
    for a in ax.ravel()[len(keys):]:
        a.axis('off')
    for a, k in zip(ax.ravel(), keys):
        r = res[k]
        im = _map(a, r['lags_s'], r['x'], r['r'], vmax, r['fwer'], cmap='PuOr_r')
        a.set_title(f'{EV.label(d, k)}\n{int(r["sig"].sum())}/{len(r["sig"])} positions beyond chance', fontsize=8)
    for a in ax[-1]:
        a.set_xlabel('lag τ (s): signal after behaviour →')
    for a in ax[:, 0]:
        a.set_ylabel('µm from the nose')
    fig.colorbar(im, ax=ax, shrink=0.7, label='r')
    fig.suptitle(f'{d.name}: correlation of each A-P position with each behaviour, at every lag', fontsize=10)
    return _save(fig, name, cfg, d)


# ----------------------------------------------------------------------------- across worms
def across(cfg, Sm: pd.DataFrame, kind: str = 'state', model: str = 'loco', value: str = 'resp'):
    """One dot per worm (sensor green, GFP purple; filled = outside the worm's own null) of ``value`` for every state
    of ``model`` (kind='state') or every movement / bending metric (kind='metric')."""
    plt = _plt()
    T = Sm[(Sm.kind == kind) & ((Sm.model == model) if kind == 'state' else True)]
    keys = list(dict.fromkeys(T.key))
    names = {k: T.loc[T.key == k, 'name'].iloc[0] for k in keys}
    sigcol = {'resp': 'resp_outside_null', 'S_diff': 'S_p', 'dS_diff': 'dS_p', 'r_S': 'r_S_p',
              'r_best': 'lag_significant'}.get(value)
    fig, ax = plt.subplots(figsize=(cfg.style.width, 4.2))
    for i, k in enumerate(keys):
        for j, g in enumerate(('g5ht', 'gfp')):
            R = T[(T.key == k) & (T.group == g)]
            v = R[value].to_numpy(float)
            if sigcol:
                s = R[sigcol].to_numpy()
                sig = (s.astype(float) < 0.05) if sigcol.endswith('_p') else s.astype(bool)
            else:
                sig = np.ones(len(v), bool)
            x = i + (j - 0.5) * 0.36 + np.random.default_rng(i * 2 + j).normal(0, 0.04, len(v))
            ax.scatter(x[sig], v[sig], s=28, color=GROUP_COLORS[g], label=f'{g} (beyond chance)' if i == 0 else None)
            ax.scatter(x[~sig], v[~sig], s=28, facecolors='none', edgecolors=GROUP_COLORS[g],
                       label=f'{g} (within chance)' if i == 0 else None)
            if np.isfinite(v).any():
                ax.plot([i + (j - 0.5) * 0.36 - 0.13, i + (j - 0.5) * 0.36 + 0.13], [np.nanmedian(v)] * 2, color='k', lw=2)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(len(keys)), [names[k] for k in keys], rotation=25, ha='right', fontsize=8)
    yl = {'resp': f'mean ΔS {cfg.evoke.post_s[0]:g}–{cfg.evoke.post_s[1]:g} s after the onset (pooled SD)',
          'S_diff': 'S in state − mean S (pooled SD)', 'dS_diff': 'dS/dt in state − mean', 'r_S': 'r with S at lag 0',
          'r_best': 'peak cross-correlation with S', 'best_lag_s': 'lag of the peak (s; > 0 = behaviour after S)',
          'frac_time': 'fraction of time / mean value'}.get(value, value)
    ax.set_ylabel(yl)
    ax.legend(fontsize=7, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return _save(fig, f'across_{kind}_{model}_{value}', cfg)
