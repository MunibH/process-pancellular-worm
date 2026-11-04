"""The signal follows movement: S as a leaky integral of velocity, at the group level and around single movements
(section 6 of ``normalization_decoding_20261022.ipynb``; ``tau_sweep`` and the group model run in
``run_norm_decode.py --stage couple``, everything else is cheap and runs in the notebook).

Observation behind this module: S barely correlates with instantaneous velocity, but correlates positively with
velocity integrated over the past ~20–60 s in every sensor worm, while the GFP controls have no consistent sign.

    tau_sweep            corr(S, LI_τ(v)) and the scale-sensitive cov (ΔS per SD of LI_τ(v)) vs τ, shift nulls
    fit_group_leaky      M3: one leaky integrator per group, S_i = g · LI_τ(v_i) + c_i in pooled units
    group_leaky_scores   M3 held out: leave-one-worm-out within a group, and transfer to the other group
    bouts / event_table  forward and reverse bouts from velocity: onset / offset responses, duration, displacement
    dsdt_tuning          mean dS/dt in velocity bins (a leaky integrator gives a line through 0)
    signal_triggered_velocity   velocity around peaks and troughs of S
    single_worm_figure   every readout of sections 4–6 on one worm

LI_τ(v) = ``norm_decode.leaky_integral`` = causal exponentially weighted mean of velocity (mm/s), τ = 0 is v itself.
Signal units: ΔR/R with the worm mean removed, divided by the worm's scale under the chosen normalisation.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from . import normalization as nd
from . import scale_metrics as sm

TAUS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0)
M3_TAUS = np.array([2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0])
SWEEP_CSV = os.path.join(nd.CACHE_DIR, 'tau_sweep.csv')
M3_FIT_CSV = os.path.join(nd.CACHE_DIR, 'group_leaky_fits.csv')
M3_PROFILE_CSV = os.path.join(nd.CACHE_DIR, 'group_leaky_profile.csv')
M3_SCORES_CSV = os.path.join(nd.CACHE_DIR, 'group_leaky_scores.csv')
VARCORR_CSV = os.path.join(nd.CACHE_DIR, 'variable_correlations.csv')
WIN_S = (-30.0, 60.0)


class _quiet(warnings.catch_warnings):
    """Silence the empty-slice RuntimeWarnings of nan-means over short or gappy windows."""
    def __enter__(self):
        out = super().__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)
        return out


def _shifts(n, dt, n_shift, rng, min_shift_s=60.0):
    k = int(round(min_shift_s / dt))
    k = k if n > 2 * k else n // 4
    return rng.integers(k, n - k, size=n_shift)


def _corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ----------------------------------------------------------------------------- τ sweep
def tau_sweep(worms: dict, taus=TAUS, n_shift: int = 200, seed: int = 0, var: str = 'vel_lp') -> pd.DataFrame:
    """Per worm and τ: r = corr(S, LI_τ(x)), cov = ΔS per SD of LI_τ(x) (= r · SD(S), in ΔR/R, scale-sensitive),
    and their circular-shift null 2.5/97.5% (S rolled ≥ 60 s against the behaviour variable ``var``) with a
    two-sided p."""
    rng = np.random.default_rng(seed)
    rows = []
    for n, W in worms.items():
        T = sm.signal_table(W)
        y, v, dt = T['y'].to_numpy(float), T[var].to_numpy(float), W['dt']
        if np.isfinite(v).sum() < 30:
            continue
        sh = _shifts(y.size, dt, n_shift, rng)
        for tau in taus:
            x = nd.leaky_integral(v, dt, tau)
            r = _corr(y, x)
            null = np.array([_corr(np.roll(y, s), x) for s in sh])
            null = null[np.isfinite(null)]
            sd = np.nanstd(y[np.isfinite(x)])
            rows.append({'worm': n, 'group': W['group'], 'var': var, 'tau': tau, 'r': r, 'cov': r * sd,
                         'null_lo': np.percentile(null, 2.5) if null.size else np.nan,
                         'null_hi': np.percentile(null, 97.5) if null.size else np.nan,
                         'cov_null_lo': np.percentile(null, 2.5) * sd if null.size else np.nan,
                         'cov_null_hi': np.percentile(null, 97.5) * sd if null.size else np.nan,
                         'p': (1 + np.sum(np.abs(null) >= abs(r))) / (1 + null.size)
                         if null.size and np.isfinite(r) else np.nan})
    return pd.DataFrame(rows)


def _var_rows(ts: pd.DataFrame, var: str) -> pd.DataFrame:
    return ts[ts['var'] == var] if 'var' in ts else ts


def sign_test_table(ts: pd.DataFrame, var: str = 'vel_lp') -> pd.DataFrame:
    """Per group and τ: how many worms have r > 0, the two-sided binomial sign-test p, the mean r and the number of
    worms beating their own null (p < 0.05) with a positive / negative r."""
    from scipy.stats import binomtest
    ts = _var_rows(ts, var)
    rows = []
    for (g, tau), x in ts.dropna(subset=['r']).groupby(['group', 'tau']):
        k, n = int((x.r > 0).sum()), len(x)
        rows.append({'group': g, 'tau': tau, 'n_pos': k, 'n': n, 'sign_p': binomtest(k, n).pvalue,
                     'mean_r': x.r.mean(), 'sig_pos': int(((x.p < 0.05) & (x.r > 0)).sum()),
                     'sig_neg': int(((x.p < 0.05) & (x.r < 0)).sum())})
    return pd.DataFrame(rows).set_index(['group', 'tau'])


def tau_sweep_figure(ts: pd.DataFrame, worms: dict, method: str = 'z_pooled', var: str = 'vel_lp', figsize=(15, 4.5)):
    """Left: r vs τ, one thin line per worm, group mean ± SEM thick, shading = mean per-worm null 95% band.
    Right: the scale-sensitive version, ΔS per SD of LI_τ(x) in ``method`` units."""
    import matplotlib.pyplot as plt
    T = sm.rescale(_var_rows(ts, var), worms, method)
    vn = nd.BEHAVIOUR_VARS[var]
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, col, lo, hi, lab in ((axes[0], 'r', 'null_lo', 'null_hi', f'corr(S, LI_τ({vn}))'),
                                 (axes[1], 'cov', 'cov_null_lo', 'cov_null_hi',
                                  f'ΔS per SD of LI_τ({vn})  [{nd.METHOD_LABELS[method]}]')):
        for g in nd.GROUPS:
            x = T[T.group == g]
            for n, w in x.groupby('worm'):
                ax.plot(w.tau, w[col], c=nd.GROUP_COLORS[g], lw=0.7, alpha=0.45)
            m = x.groupby('tau')[col]
            ax.errorbar(m.mean().index, m.mean(), m.sem(), c=nd.GROUP_COLORS[g], lw=2.2, marker='o', ms=4,
                        capsize=2, label=f'{g} (n={x.worm.nunique()})')
            if col == 'r':
                b = x.groupby('tau')[[lo, hi]].mean()
                ax.fill_between(b.index, b[lo], b[hi], color=nd.GROUP_COLORS[g], alpha=0.08, lw=0)
        ax.axhline(0, c='k', lw=0.6)
        ax.set_xscale('symlog', linthresh=2)
        ticks = sorted(T.tau.unique())
        ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
        ax.set_xlabel(f'{vn} integration time τ (s); 0 = same time')
        ax.set_ylabel(lab)
        ax.legend(fontsize=8)
    axes[0].set_title('correlation (scale-invariant); shaded = mean per-worm shift-null 95%', fontsize=9)
    axes[1].set_title(f'signal per unit of integrated {vn} (scale-sensitive)', fontsize=9)
    fig.suptitle(f'S against {vn}: same time vs integrated over the past τ', fontsize=11)
    fig.tight_layout()
    return fig


def tau_heatmap(ts: pd.DataFrame, var: str = 'vel_lp', figsize=(8, 5.5)):
    """Worms (sensor block, then control) × τ coloured by r; * = beats the worm's own shift null (p < 0.05)."""
    import matplotlib.pyplot as plt
    ts = _var_rows(ts, var)
    P = ts.pivot(index='worm', columns='tau', values='r')
    Q = ts.pivot(index='worm', columns='tau', values='p')
    order = [n for g in nd.GROUPS for n in ts[ts.group == g].worm.unique()]
    P, Q = P.loc[order], Q.loc[order]
    fig, ax = plt.subplots(figsize=figsize)
    lim = np.nanmax(np.abs(P.to_numpy()))
    im = ax.imshow(P.to_numpy(), cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            if Q.iat[i, j] < 0.05:
                ax.text(j, i, '*', ha='center', va='center', fontsize=11)
    ax.set_xticks(range(P.shape[1]), [f'{t:g}' for t in P.columns])
    ax.set_yticks(range(P.shape[0]), P.index)
    grp = ts.drop_duplicates('worm').set_index('worm').group
    for t, n in zip(ax.get_yticklabels(), P.index):
        t.set_color(nd.GROUP_COLORS[grp[n]])
    nb = (grp.loc[order] == nd.GROUPS[0]).sum()
    ax.axhline(nb - 0.5, c='k', lw=1.5)
    ax.set_xlabel('τ (s)')
    fig.colorbar(im, ax=ax, label=f'corr(S, LI_τ({nd.BEHAVIOUR_VARS[var]}))')
    ax.set_title(f'per-worm correlation with integrated {nd.BEHAVIOUR_VARS[var]} (* p < 0.05 vs shift null)', fontsize=10)
    fig.tight_layout()
    return fig


def integration_examples(worms: dict, names, tau: float = 30.0, method: str = 'z_pooled', var: str = 'vel_lp',
                         figsize=None):
    """Per worm: S (black, ``method`` units), the best linear match of LI_τ(v) (colour) and of instantaneous
    velocity (grey), each scaled by least squares onto S, with their r. Shared y-axis."""
    import matplotlib.pyplot as plt
    sc = sm.scales(worms, method)
    fig, axes = plt.subplots(len(names), 1, figsize=figsize or (15, 1.9 * len(names) + 0.6), sharey=True,
                             squeeze=False)
    for ax, n in zip(axes[:, 0], names):
        W = worms[n]
        T = sm.signal_table(W)
        y = T['y'].to_numpy(float) / sc[n]
        t = nd._t(W)
        nd._shade_states(ax, W, alpha=0.2)
        ax.plot(t, y, c='k', lw=1.0, label='S')
        for tt, c, lw in ((0.0, '0.55', 0.6), (tau, nd.GROUP_COLORS[W['group']], 1.6)):
            x = nd.leaky_integral(T[var].to_numpy(float), W['dt'], tt)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 30:
                continue
            b = np.polyfit(x[m], y[m], 1)
            vn = nd.BEHAVIOUR_VARS[var]
            lab = f'{vn} (same time)' if tt == 0 else f'LI_{tau:g}s({vn})'
            ax.plot(t, np.polyval(b, x), c=c, lw=lw, label=f'{lab}: r = {_corr(y, x):.2f}')
        nd.tight_x(ax, t)
        ax.set_ylabel(n, fontsize=8, rotation=0, ha='right', va='center', color=nd.GROUP_COLORS[W['group']])
        ax.legend(fontsize=7, loc='upper right', ncol=3)
        ax.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel('time from encounter (s)')
    fig.suptitle(f'S against {nd.BEHAVIOUR_VARS[var]}, same time vs integrated over {tau:g} s (each scaled onto S by least '
                 f'squares; {nd.METHOD_LABELS[method]}, shared y)', fontsize=10)
    fig.tight_layout(h_pad=0.2)
    return fig


# ----------------------------------------------------------------------------- M3: group leaky integrator
def _xy(worms: dict, names, method: str = 'z_pooled'):
    """Per worm: (S in ``method`` units, velocity, dt)."""
    sc = sm.scales(worms, method)
    out = {}
    for n in names:
        T = sm.signal_table(worms[n])
        out[n] = (T['y'].to_numpy(float) / sc[n], T['vel_lp'].to_numpy(float), worms[n]['dt'])
    return out


def _pooled_slope(xy: dict, names, tau):
    """Least-squares g of S_i = g · LI_τ(v_i) + c_i over ``names`` (per-worm intercepts), and the R²."""
    sxy = sxx = syy = 0.0
    for n in names:
        y, v, dt = xy[n]
        x = nd.leaky_integral(v, dt, tau)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 30:
            continue
        xc, yc = x[m] - x[m].mean(), y[m] - y[m].mean()
        sxy, sxx, syy = sxy + xc @ yc, sxx + xc @ xc, syy + yc @ yc
    g = sxy / sxx if sxx > 0 else np.nan
    return g, (g * sxy / syy if syy > 0 else np.nan)


def fit_group_leaky(xy: dict, names, taus=M3_TAUS):
    """(τ, g, R², profile of R² over τ) for one group model; g in signal units per mm/s of LI_τ(v)."""
    prof = [(t, *_pooled_slope(xy, names, t)) for t in taus]
    i = int(np.nanargmax([p[2] for p in prof]))
    return prof[i][0], prof[i][1], prof[i][2], pd.DataFrame(prof, columns=['tau', 'g', 'r2'])


def _heldout(xy, n, tau, g, n_shift, rng):
    """Score a fixed group model on worm ``n``: block-centred R² and sd_beh (as in scale_metrics) with a shift null."""
    y, v, dt = xy[n]
    p = g * nd.leaky_integral(v, dt, tau)
    bid = np.full(y.size, -1)
    ok = np.isfinite(y) & np.isfinite(p)
    for b, blk in enumerate(np.array_split(np.arange(y.size), sm.N_BLOCKS)):
        bid[blk[ok[blk]]] = b
    r2, sd, _, _ = sm._score((p[None], bid), y)
    null = [sm._score((p[None], bid), np.roll(y, s))[:2] for s in _shifts(y.size, dt, n_shift, rng)]
    nr2, nsd = np.array([x[0] for x in null], float), np.array([x[1] for x in null], float)
    nr2[~np.isfinite(nr2)] = np.nan
    return {'r2': r2 if np.isfinite(r2) else np.nan, 'sd_beh': sd, 'r2_null95': np.nanpercentile(nr2, 95),
            'sd_beh_null95': np.nanpercentile(nsd, 95), 'p_r2': (1 + np.nansum(nr2 >= r2)) / (1 + np.isfinite(nr2).sum())}


def run_group_leaky(worms: dict, method: str = 'z_pooled', n_boot: int = 500, n_shift: int = 200, seed: int = 0):
    """M3 for both groups: the fit with worm-bootstrap CIs of τ and g, per-worm slopes at the group τ, the R²
    profile over τ, and held-out scores (LOWO within group, transfer to the other group). Returns
    (fits, profile, scores) DataFrames; g is reported per GAIN_UNIT (0.01 mm/s)."""
    rng = np.random.default_rng(seed)
    xy = _xy(worms, list(worms), method)
    fits, prof, scores = [], [], []
    for g in nd.GROUPS:
        names = [n for n in nd.by_group(worms, g) if np.isfinite(xy[n][0]).sum() > 100]
        tau, gain, r2, P = fit_group_leaky(xy, names)
        prof.append(P.assign(group=g))
        boot = np.array([fit_group_leaky(xy, list(rng.choice(names, len(names))))[:2] for _ in range(n_boot)])
        per = np.array([_pooled_slope(xy, [n], tau)[0] for n in names])
        fits.append({'group': g, 'n_worms': len(names), 'tau': tau, 'tau_lo': np.percentile(boot[:, 0], 2.5),
                     'tau_hi': np.percentile(boot[:, 0], 97.5), 'g': gain * sm.GAIN_UNIT,
                     'g_lo': np.nanpercentile(boot[:, 1], 2.5) * sm.GAIN_UNIT,
                     'g_hi': np.nanpercentile(boot[:, 1], 97.5) * sm.GAIN_UNIT, 'r2_in_sample': r2,
                     'g_worm_mean': np.nanmean(per) * sm.GAIN_UNIT, 'g_worm_sd': np.nanstd(per) * sm.GAIN_UNIT,
                     'n_worm_g_pos': int(np.sum(per > 0)), 'method': method})
        for n in names:                                               # leave one worm out within the group
            t_, g_, _, _ = fit_group_leaky(xy, [m for m in names if m != n])
            scores.append({'scheme': f'{g}>{g}', 'worm': n, 'group': g, 'tau': t_, 'g': g_ * sm.GAIN_UNIT,
                           **_heldout(xy, n, t_, g_, n_shift, rng)})
        for other in nd.GROUPS:                                       # transfer to the other group
            if other == g:
                continue
            for n in nd.by_group(worms, other):
                if np.isfinite(xy[n][0]).sum() > 100:
                    scores.append({'scheme': f'{g}>{other}', 'worm': n, 'group': other, 'tau': tau,
                                   'g': gain * sm.GAIN_UNIT, **_heldout(xy, n, tau, gain, n_shift, rng)})
    return pd.DataFrame(fits).set_index('group'), pd.concat(prof), pd.DataFrame(scores)


def group_model_figure(fits, prof, scores, worms: dict, method: str = 'z_pooled', figsize=(16, 4.2)):
    """(a) R² of the group model over τ; (b) group gain with bootstrap CI and the per-worm gains at the group τ;
    (c, d) held-out sd_beh and R² per scheme (dots = worms, grey tick = shift-null 95th pct)."""
    import matplotlib.pyplot as plt
    xy = _xy(worms, list(worms), method)
    fig, ax = plt.subplots(1, 4, figsize=figsize, gridspec_kw={'width_ratios': [1.1, 0.9, 1.3, 1.3]})
    for g in nd.GROUPS:
        p = prof[prof.group == g]
        ax[0].plot(p.tau, p.r2, c=nd.GROUP_COLORS[g], marker='o', ms=4, label=f"{g}: τ = {fits.loc[g, 'tau']:g} s "
                   f"[{fits.loc[g, 'tau_lo']:g}–{fits.loc[g, 'tau_hi']:g}]")
    ax[0].set_xscale('log')
    ax[0].set_xlabel('τ (s)')
    ax[0].set_ylabel('in-sample R² of the group model')
    ax[0].legend(fontsize=7)
    ax[0].set_title('time constant', fontsize=9)
    for i, g in enumerate(nd.GROUPS):
        f = fits.loc[g]
        names = [n for n in nd.by_group(worms, g) if n in xy and np.isfinite(xy[n][0]).sum() > 100]
        per = np.array([_pooled_slope(xy, [n], f['tau'])[0] for n in names]) * sm.GAIN_UNIT
        ax[1].scatter(i + np.linspace(-0.12, 0.12, per.size), per, c=nd.GROUP_COLORS[g], s=16, zorder=3)
        ax[1].errorbar(i + 0.25, f['g'], [[f['g'] - f['g_lo']], [f['g_hi'] - f['g']]], fmt='s', c='k', capsize=3)
    ax[1].axhline(0, c='k', lw=0.6)
    ax[1].set_xticks(range(len(nd.GROUPS)), nd.GROUPS)
    ax[1].set_ylabel(f'g: ΔS per 0.01 mm/s  [{nd.METHOD_LABELS[method]}]')
    ax[1].set_title('gain (square = group ± 95% CI, dots = worms)', fontsize=9)
    sch = [f'{a}>{b}' for a in nd.GROUPS for b in nd.GROUPS]
    for a_, col, nul, lab in ((ax[2], 'sd_beh', 'sd_beh_null95', 'held-out sd_beh (√ explained var.)'),
                              (ax[3], 'r2', 'r2_null95', 'held-out R²')):
        for j, s in enumerate(sch):
            x = scores[scores.scheme == s]
            xs = j + np.linspace(-0.15, 0.15, len(x)) if len(x) else []
            a_.scatter(xs, x[col], c=nd.SCHEME_COLORS.get(s, 'k'), s=18, zorder=3)
            a_.scatter(xs, x[nul], marker='_', c='0.45', s=60, zorder=2)
            if len(x):
                a_.hlines(np.nanmean(x[col]), j - 0.25, j + 0.25, color='k', lw=1.5)
        a_.axhline(0, c='k', lw=0.6)
        a_.set_xticks(range(len(sch)), sch, fontsize=8)
        a_.set_title(lab, fontsize=9)
    ax[3].set_ylim(max(ax[3].get_ylim()[0], -1), None)
    fig.suptitle(f'M3: one leaky integrator per group (S_i = g · LI_τ(v_i) + c_i), {nd.METHOD_LABELS[method]}',
                 fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- bouts and movement-aligned views
def bouts(vel: np.ndarray, state: np.ndarray, k: int, dt: float, min_dur_s: float = 1.0) -> pd.DataFrame:
    """Runs of ``state == k`` lasting ≥ ``min_dur_s``: onset, offset (first frame after), duration (s) and
    displacement = ∫ v dt over the bout (mm, signed)."""
    s = (state == k).astype(int)
    on = np.flatnonzero(np.diff(np.r_[0, s]) == 1)
    off = np.flatnonzero(np.diff(np.r_[s, 0]) == -1) + 1
    keep = (off - on) >= max(1, int(round(min_dur_s / dt)))
    rows = [{'onset': a, 'offset': b, 'duration': (b - a) * dt, 'displacement': np.nansum(vel[a:b]) * dt}
            for a, b in zip(on[keep], off[keep])]
    return pd.DataFrame(rows, columns=['onset', 'offset', 'duration', 'displacement'])


def _windows(x, idx, dt, win_s=WIN_S):
    lo, hi = int(round(win_s[0] / dt)), int(round(win_s[1] / dt))
    rel = np.arange(lo, hi + 1) * dt
    W = np.full((len(idx), rel.size), np.nan)
    for i, c in enumerate(idx):
        a, b = c + lo, c + hi + 1
        src = x[max(a, 0):min(b, x.size)]
        W[i, max(0, -a):max(0, -a) + src.size] = src
    return rel, W


EVENT_SETS = {'vel_lp': ('reverse', 'forward'), 'speed_lp': ('move',), 'head_move': ('burst',),
              'head_curv_lp': ('bend',)}
EVENT_LABELS = {'reverse': 'reverse', 'forward': 'forward', 'move': 'movement (pause → moving)',
                'burst': 'head-movement burst', 'bend': 'large head bend'}
EVENT_SHORT = {'reverse': 'reverse', 'forward': 'forward', 'move': 'move', 'burst': 'head burst', 'bend': 'head bend'}
EVENT_RULES = {'burst': (75.0, 2.0, 10.0), 'bend': (85.0, 1.0, 10.0)}      # (percentile, min dur s, min sep s)


def _event_indicator(T: pd.DataFrame, ev: str) -> np.ndarray:
    """Per-frame indicator of being inside an event of type ``ev`` (velocity events from the vel_lp state;
    head events from the worm's own percentile of head_move or |head_curv_lp|)."""
    st = T['state'].to_numpy(float)
    if ev in ('reverse', 'forward'):
        return (st == {'reverse': -1, 'forward': 1}[ev]).astype(float)
    if ev == 'move':
        return np.where(np.isfinite(st), (st != 0).astype(float), 0.0)
    x = T['head_move'].to_numpy(float) if ev == 'burst' else np.abs(T['head_curv_lp'].to_numpy(float))
    thr = np.nanpercentile(x, EVENT_RULES[ev][0]) if np.isfinite(x).any() else np.inf
    return np.where(np.isfinite(x), (x > thr).astype(float), 0.0)


def _min_sep(B: pd.DataFrame, dt: float, sep_s: float) -> pd.DataFrame:
    keep, last = [], -np.inf
    for i, on in enumerate(B.onset.to_numpy()):
        if on - last >= sep_s / dt:
            keep.append(i)
            last = on
    return B.iloc[keep].reset_index(drop=True)


def event_table(worms: dict, method: str = 'z_pooled', win_s=WIN_S, var: str = 'vel_lp') -> tuple:
    """Every event of ``var``'s event types (``EVENT_SETS``) in every worm: duration, ``displacement`` = ∫ var dt
    over the bout, the onset response (mean S over 0…+20 s after onset − mean over −20…−5 s), the change over the
    bout (S at offset − S at onset) and the offset response (mean S over 0…+20 s after offset − mean over −5…0 s),
    in ``method`` units. Also returns the aligned windows {worm|event|align: (rel, S windows, var windows)} for
    heatmaps (rows in the table's order)."""
    sc = sm.scales(worms, method)
    rows, win = [], {}
    for n, W in worms.items():
        T = sm.signal_table(W)
        y, x, dt = T['y'].to_numpy(float) / sc[n], T[var].to_numpy(float), W['dt']
        if np.isfinite(x).sum() < 30:
            continue
        for ev in EVENT_SETS[var]:
            ind = _event_indicator(T, ev)
            pct, min_dur, sep = EVENT_RULES.get(ev, (None, 1.0, 0.0))
            B = bouts(x, ind, 1, dt, min_dur_s=min_dur)
            if sep and not B.empty:
                B = _min_sep(B, dt, sep)
            if B.empty:
                continue
            for align in ('onset', 'offset'):
                rel, Sw = _windows(y, B[align].to_numpy(), dt, win_s)
                _, Xw = _windows(x, B[align].to_numpy(), dt, win_s)
                win[f'{n}|{ev}|{align}'] = (rel, Sw, Xw)
            with _quiet():
                rel, Sw, _ = win[f'{n}|{ev}|onset']
                on_resp = np.nanmean(Sw[:, (rel >= 0) & (rel <= 20)], 1) - np.nanmean(Sw[:, (rel >= -20) & (rel <= -5)], 1)
                rel, Sw, _ = win[f'{n}|{ev}|offset']
                off_resp = np.nanmean(Sw[:, (rel >= 0) & (rel <= 20)], 1) - np.nanmean(Sw[:, (rel >= -5) & (rel <= 0)], 1)
            d = B.assign(worm=n, group=W['group'], event=ev, var=var, on_resp=on_resp, off_resp=off_resp,
                         bout_change=y[np.minimum(B.offset, y.size - 1)] - y[B.onset])
            rows.append(d)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), win


def aligned_average_figure(win: dict, worms: dict, align: str = 'offset', method: str = 'z_pooled',
                           var: str = 'vel_lp', plot_individuals=True, figsize=None):
    """Event-aligned S (top, ``method`` units) and the behaviour variable (bottom) for each of ``var``'s event
    types: per-worm means thin, group mean ± SEM over worms thick; sensor and control share every axis."""
    import matplotlib.pyplot as plt
    events = EVENT_SETS[var]
    fig, axes = plt.subplots(2, len(events), figsize=figsize or (7.5 * len(events), 6), sharex=True, sharey='row',
                             squeeze=False)
    for j, ev in enumerate(events):
        for row, idx in ((0, 1), (1, 2)):
            ax = axes[row, j]
            for g in nd.GROUPS:
                M = []
                for n in nd.by_group(worms, g):
                    k = f'{n}|{ev}|{align}'
                    if k in win:
                        rel, X = win[k][0], win[k][idx]
                        with _quiet():
                            X = X - (np.nanmean(X[:, (rel >= -20) & (rel <= -5)], 1, keepdims=True) if row == 0 else 0)
                            mu = np.nanmean(X, 0)
                        M.append(mu)
                        if plot_individuals:
                            ax.plot(rel, mu, c=nd.GROUP_COLORS[g], lw=0.5, alpha=0.4)
                if M:
                    M = np.array(M)
                    with _quiet():
                        mu, se = np.nanmean(M, 0), np.nanstd(M, 0) / np.sqrt(np.sum(np.isfinite(M), 0).clip(1))
                    ax.fill_between(rel, mu - se, mu + se, color=nd.GROUP_COLORS[g], alpha=0.25, lw=0)
                    ax.plot(rel, mu, c=nd.GROUP_COLORS[g], lw=2, label=f'{g} (n={len(M)})')
                    ax.set_xlim(rel[0], rel[-1])
            ax.axvline(0, c='k', lw=0.6)
            ax.axhline(0, c='k', lw=0.4)
        axes[0, j].set_title(f'{EVENT_LABELS[ev]} {align}', fontsize=9)
        axes[1, j].set_xlabel(f'time from {EVENT_LABELS[ev]} {align} (s)')
        axes[0, j].legend(fontsize=7)
    axes[0, 0].set_ylabel(f'ΔS (baseline −20…−5 s)\n[{nd.METHOD_LABELS[method]}]')
    axes[1, 0].set_ylabel(nd.BEHAVIOUR_UNITS[var])
    fig.suptitle(f'signal and {nd.BEHAVIOUR_VARS[var]} aligned to the {align} of each event', fontsize=10)
    fig.tight_layout()
    return fig


def dose_response_figure(ev: pd.DataFrame, x: str = 'duration', y: str = 'on_resp', var: str = 'vel_lp',
                         figsize=None):
    """One dot per event: the signal response ``y`` against the event's ``x`` (duration or |∫ var dt|, log),
    per group with a least-squares line and Spearman ρ; one panel per event type."""
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    events = EVENT_SETS[var]
    fig, axes = plt.subplots(1, len(events), figsize=figsize or (6.5 * len(events), 4.2), sharey=True, squeeze=False)
    for ax, e in zip(axes[0], events):
        d = ev[ev.event == e].copy()
        d['xv'] = d[x].abs()
        for g in nd.GROUPS:
            q = d[(d.group == g) & np.isfinite(d[y]) & (d.xv > 0)]
            if len(q) < 3:
                continue
            ax.scatter(q.xv, q[y], s=7, alpha=0.35, c=nd.GROUP_COLORS[g])
            b = np.polyfit(np.log10(q.xv), q[y], 1)
            xx = np.logspace(np.log10(q.xv.min()), np.log10(q.xv.max()), 20)
            rho, p = spearmanr(q.xv, q[y])
            ax.plot(xx, np.polyval(b, np.log10(xx)), c=nd.GROUP_COLORS[g], lw=2,
                    label=f'{g}: ρ = {rho:.2f} (p = {p:.2g}, n = {len(q)})')
        ax.set_xscale('log')
        ax.axhline(0, c='k', lw=0.5)
        ax.set_xlabel(f"{EVENT_LABELS[e]} " + ('duration (s)' if x == 'duration'
                                                 else f'|∫ {nd.BEHAVIOUR_VARS[var]} dt|'))
        ax.set_title(f'{EVENT_LABELS[e]}s', fontsize=9)
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel({'on_resp': 'onset response ΔS (0…20 s)', 'off_resp': 'offset response ΔS (0…20 s)',
                           'bout_change': 'ΔS over the event'}.get(y, y))
    fig.suptitle('dose-response: does a longer / larger event move the signal more? (pooled units)', fontsize=10)
    fig.tight_layout()
    return fig


def duration_split_figure(ev: pd.DataFrame, win: dict, var: str = 'vel_lp', figsize=None):
    """Onset-aligned S split by event duration (shorter vs longer than the median of that group and event)."""
    import matplotlib.pyplot as plt
    events = EVENT_SETS[var]
    fig, axes = plt.subplots(1, 2 * len(events), figsize=figsize or (7.5 * len(events), 4), sharey=True, squeeze=False)
    axes = axes[0]
    k = 0
    for e in events:
        for g in nd.GROUPS:
            ax = axes[k]
            k += 1
            d = ev[(ev.event == e) & (ev.group == g)]
            if d.empty:
                continue
            med = d.duration.median()
            for lab, sel, c in (('short', d.duration <= med, '0.6'), ('long', d.duration > med, nd.GROUP_COLORS[g])):
                M = []
                for n, q in d[sel].groupby('worm'):
                    rel, Sw, _ = win[f'{n}|{e}|onset']
                    allw = ev[(ev.worm == n) & (ev.event == e)].index
                    rows = np.searchsorted(allw, q.index)
                    with _quiet():
                        X = Sw[rows] - np.nanmean(Sw[rows][:, (rel >= -20) & (rel <= -5)], 1, keepdims=True)
                        M.append(np.nanmean(X, 0))
                if M:
                    with _quiet():
                        M = np.array(M)
                        mu, se = np.nanmean(M, 0), np.nanstd(M, 0) / np.sqrt(len(M))
                    ax.fill_between(rel, mu - se, mu + se, color=c, alpha=0.25, lw=0)
                    ax.plot(rel, mu, c=c, lw=2, label=f'{lab} (≤ / > {med:.1f} s)')
                    ax.set_xlim(rel[0], rel[-1])
            ax.axvline(0, c='k', lw=0.5)
            ax.axhline(0, c='k', lw=0.5)
            ax.set_title(f'{g}: {EVENT_LABELS[e]} onsets', fontsize=9)
            ax.set_xlabel('time from onset (s)')
            ax.legend(fontsize=7)
    axes[0].set_ylabel('ΔS (pooled units)')
    fig.suptitle('onset-aligned signal for short vs long events (mean ± SEM over worms)', fontsize=10)
    fig.tight_layout()
    return fig


def population_raster(ev: pd.DataFrame, win: dict, event: str = None, align: str = 'onset', vlim=None,
                      var: str = 'vel_lp', figsize=(13, 9)):
    """Every event of every worm as a row (sensor worms above control worms, sorted by duration within a worm):
    baseline-subtracted S (left, one colour scale) and the behaviour variable (right)."""
    import matplotlib.pyplot as plt
    event = event or EVENT_SETS[var][0]
    blocks, vblocks, labels, rel = [], [], [], None
    for g in nd.GROUPS:
        for n in ev[ev.group == g].worm.unique():
            k = f'{n}|{event}|{align}'
            if k not in win:
                continue
            rel, Sw, Vw = win[k]
            d = ev[(ev.worm == n) & (ev.event == event)]
            o = np.argsort(d.duration.to_numpy())
            with _quiet():
                Sw = Sw - np.nanmean(Sw[:, (rel >= -20) & (rel <= -5)], 1, keepdims=True)
            blocks.append(Sw[o])
            vblocks.append(Vw[o])
            labels.append((n, g, len(o)))
    S, V = np.vstack(blocks), np.vstack(vblocks)
    vlim = vlim or np.nanpercentile(np.abs(S), 98)
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    ext = [rel[0], rel[-1], S.shape[0], 0]
    im = axes[0].imshow(S, aspect='auto', cmap='RdBu_r', vmin=-vlim, vmax=vlim, extent=ext, interpolation='nearest')
    if var in ('vel_lp', 'head_curv_lp'):                       # signed variables: diverging around 0
        vl = np.nanpercentile(np.abs(V), 98)
        im2 = axes[1].imshow(V, aspect='auto', cmap='PuOr_r', vmin=-vl, vmax=vl, extent=ext, interpolation='nearest')
    else:
        im2 = axes[1].imshow(V, aspect='auto', cmap='viridis', vmin=0, vmax=np.nanpercentile(V, 98), extent=ext,
                             interpolation='nearest')
    y0 = 0
    for n, g, k in labels:
        for a in axes:
            a.axhline(y0, c='k', lw=0.4)
        axes[0].text(rel[0] - 1, y0 + k / 2, n, ha='right', va='center', fontsize=7, color=nd.GROUP_COLORS[g])
        y0 += k
    for a in axes:
        a.axvline(0, c='k', lw=0.6)
        a.set_xlabel(f'time from {EVENT_LABELS[event]} {align} (s)')
    axes[0].set_yticks([])
    fig.colorbar(im, ax=axes[0], fraction=0.04, label='ΔS (pooled units)')
    fig.colorbar(im2, ax=axes[1], fraction=0.04, label=nd.BEHAVIOUR_UNITS[var])
    axes[0].set_title(f'signal around every {EVENT_LABELS[event]} {align} (rows sorted by duration within a worm)',
                      fontsize=9)
    axes[1].set_title(nd.BEHAVIOUR_VARS[var], fontsize=9)
    fig.tight_layout()
    return fig


def dsdt_tuning(worms: dict, method: str = 'z_pooled', edges=None, deriv_s: float = 8.0, var: str = 'vel_lp',
                nbins: int = 12) -> pd.DataFrame:
    """Per worm and bin of the behaviour variable: mean dS/dt (Savitzky–Golay derivative over ``deriv_s``,
    ``method`` units per s) and the number of frames. Bins: fixed ±0.06 mm/s for velocity, otherwise the pooled
    2–98th percentile range of the variable in ``nbins`` bins. A leaky integrator of velocity gives a rising line
    through 0."""
    from ..common.signals import savgol as _savgol
    if edges is None:
        if var == 'vel_lp':
            edges = np.linspace(-0.06, 0.06, 13)
        else:
            allx = np.concatenate([W['D'][var].to_numpy(float) for W in worms.values()])
            edges = np.linspace(*np.nanpercentile(allx, [2, 98]), nbins + 1)
    sc = sm.scales(worms, method)
    rows = []
    for n, W in worms.items():
        T = sm.signal_table(W)
        d = _savgol(T['y'].to_numpy(float) / sc[n], int(round(deriv_s / W['dt'])), W['dt'], deriv=1)
        v = np.clip(T[var].to_numpy(float), edges[0] + 1e-12, edges[-1] - 1e-12)
        b = np.digitize(v, edges) - 1
        for i in range(len(edges) - 1):
            m = (b == i) & np.isfinite(d)
            rows.append({'worm': n, 'group': W['group'], 'var': var, 'v': (edges[i] + edges[i + 1]) / 2,
                         'dsdt': np.mean(d[m]) if m.sum() >= 5 else np.nan, 'n': int(m.sum())})
    return pd.DataFrame(rows)


def dsdt_tuning_figure(tun: pd.DataFrame, method: str = 'z_pooled', figsize=(8, 4.5)):
    """Mean dS/dt per bin of the behaviour variable (thin = worms, thick = group mean ± SEM)."""
    var = tun['var'].iloc[0] if 'var' in tun and len(tun) else 'vel_lp'
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    for g in nd.GROUPS:
        x = tun[tun.group == g]
        for n, w in x.groupby('worm'):
            ax.plot(w.v, w.dsdt, c=nd.GROUP_COLORS[g], lw=0.6, alpha=0.4)
        m = x.groupby('v').dsdt
        ax.errorbar(m.mean().index, m.mean(), m.sem(), c=nd.GROUP_COLORS[g], lw=2.2, marker='o', ms=4, capsize=2,
                    label=g)
    ax.axhline(0, c='k', lw=0.6)
    ax.axvline(0, c='k', lw=0.6)
    ax.set_xlabel(f'{nd.BEHAVIOUR_VARS[var]} ({nd.BEHAVIOUR_UNITS[var]}; bins, ends clipped)')
    ax.set_xlim(tun.v.min(), tun.v.max())
    ax.set_ylabel(f'mean dS/dt  [{nd.METHOD_LABELS[method]} per s]')
    ax.legend(fontsize=8)
    ax.set_title(f'mean dS/dt by {nd.BEHAVIOUR_VARS[var]}', fontsize=10)
    fig.tight_layout()
    return fig


def signal_triggered_velocity(worms: dict, half_s: float = 60.0, prominence_sd: float = 0.5, min_sep_s: float = 40.0,
                              var: str = 'vel_lp'):
    """The behaviour variable ``var`` around the peaks and troughs of S_s (``signal_behavior.find_events``):
    {worm|peak/trough: (rel, mean of var, n events)}."""
    from . import signal_behavior as sb
    out = {}
    for n, W in worms.items():
        D = W['D']
        pk, tr = sb.find_events(D, prominence_sd=prominence_sd, min_sep_s=min_sep_s)
        for lab, idx in (('peak', pk), ('trough', tr)):
            if len(idx) == 0:
                continue
            rel, Vw = _windows(D[var].to_numpy(float), idx, W['dt'], (-half_s, half_s))
            with _quiet():
                out[f'{n}|{lab}'] = (rel, np.nanmean(Vw, 0), len(idx))
    return out


signal_triggered_var = signal_triggered_velocity


def signal_triggered_velocity_figure(stv: dict, worms: dict, var: str = 'vel_lp', figsize=(12, 4)):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, lab in zip(axes, ('peak', 'trough')):
        for g in nd.GROUPS:
            M = [stv[f'{n}|{lab}'] for n in nd.by_group(worms, g) if f'{n}|{lab}' in stv]
            if not M:
                continue
            L = min(len(m[0]) for m in M)
            rel, X = M[0][0][:L], np.array([m[1][:L] for m in M])
            for x in X:
                ax.plot(rel, x, c=nd.GROUP_COLORS[g], lw=0.5, alpha=0.4)
            with _quiet():
                mu, se = np.nanmean(X, 0), np.nanstd(X, 0) / np.sqrt(len(X))
            ax.fill_between(rel, mu - se, mu + se, color=nd.GROUP_COLORS[g], alpha=0.25, lw=0)
            ax.plot(rel, mu, c=nd.GROUP_COLORS[g], lw=2, label=f'{g} (n={len(X)} worms, {sum(m[2] for m in M)} events)')
        ax.axvline(0, c='k', lw=0.6)
        ax.axhline(0, c='k', lw=0.4)
        ax.set_xlabel(f'time from signal {lab} (s)')
        ax.set_title(f'{nd.BEHAVIOUR_VARS[var]} around signal {lab}s', fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel(f'{nd.BEHAVIOUR_VARS[var]} ({nd.BEHAVIOUR_UNITS[var]})')
    fig.suptitle(f'the reverse view: {nd.BEHAVIOUR_VARS[var]} around peaks and troughs of S', fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- one worm, every readout
def single_worm_figure(worms: dict, name: str, coup: dict, dec_preds: dict = None, dec_res=None, win: dict = None,
                       method: str = 'z_pooled', ylim=None, var: str = 'vel_lp', figsize=(17, 13)):
    """Every metric on one worm for one behaviour variable ``var``, in ``method`` units (pass the same ``ylim``
    for two worms to compare them on one scale):
    row 1  S (black) with the held-out M1 prediction from ``var`` (colour; for velocity also M2, dashed)
    row 2  ``var`` (grey), its leaky integral LI_τ* (colour, right axis), and LI_30s decoded from S (dashed)
    row 3  sd_beh null histogram with the observed value | variance budget | kernel (M2 and the M1 exponential
           for velocity, the M1 exponential otherwise) | ΔS per SD of ``var`` vs lag
    row 4  S vs LI_τ* scatter with the fit | S, then ``var``, around the variable's first event type | S around
           the second event type (or the first type's offsets)"""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    W = worms[name]
    g = W['group']
    col = nd.GROUP_COLORS[g]
    vn, vu = nd.BEHAVIOUR_VARS[var], nd.BEHAVIOUR_UNITS[var]
    sc = sm.scales(worms, method)[name]
    T = sm.signal_table(W)
    t, dt = nd._t(W), W['dt']
    y = T['y'].to_numpy(float) / sc
    x = T[var].to_numpy(float)
    enc = coup.get('enc_all', coup['enc'])
    e1 = sm._sel(enc, 'leaky', var)
    e1 = e1[e1.worm == name].iloc[0]
    tau = e1['tau'] if np.isfinite(e1['tau']) else 30.0
    li = nd.leaky_integral(x, dt, tau)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(4, 4, figure=fig, height_ratios=[1.2, 0.9, 1.1, 1.3], hspace=0.45, wspace=0.3)

    a = fig.add_subplot(gs[0, :])
    nd._shade_states(a, W, alpha=0.2)
    a.plot(t, y, c='k', lw=0.9, label='S')
    a.plot(t, coup['preds'][sm.pkey(name, 'leaky', var)] / sc, c=col, lw=1.6,
           label=f"M1({vn}) held out: τ = {tau:g} s, CV R² = {e1['frac_beh']:.2f} (p = {e1['p_frac_beh']:.3f})")
    if var == 'vel_lp':
        e2 = sm._sel(enc, 'filter', var)
        e2 = e2[e2.worm == name].iloc[0]
        a.plot(t, coup['preds'][f'{name}|filter'] / sc, c=col, lw=1.1, ls='--',
               label=f"M2 held out: CV R² = {e2['frac_beh']:.2f} (p = {e2['p_frac_beh']:.3f})")
    nd.tight_x(a, t)
    if ylim is not None:
        a.set_ylim(*ylim)
    a.set_ylabel(f'S [{nd.METHOD_LABELS[method]}]')
    a.legend(fontsize=7, loc='upper right', ncol=3)
    a.set_title(f'{name} ({g}): signal and its prediction from {vn}', fontsize=10)

    b = fig.add_subplot(gs[1, :], sharex=a)
    nd._shade_states(b, W, alpha=0.2)
    b.plot(t, x, c='0.6', lw=0.6, label=vn)
    b2 = b.twinx()                       # the integral of a variable has a much smaller range: its own axis
    b2.plot(t, li, c=col, lw=1.6)
    b2.set_ylabel(f'LI_{tau:g}s', color=col, fontsize=8)
    b2.tick_params(labelsize=7, colors=col)
    b.plot([], [], c=col, lw=1.6, label=f'LI_{tau:g}s({vn}) (right axis)')
    if dec_preds is not None:
        tgt = nd.int_col(var)
        p = dec_preds.get(f'{method}|{tgt}|{g}>{g}|{name}')
        if p is not None:
            b3 = b.twinx()
            b3.spines['right'].set_position(('axes', 1.06))
            b3.plot(t, p, c='k', lw=1.1, ls='--')
            b3.tick_params(labelsize=7)
            b3.set_ylabel('decoded', fontsize=8)
            lab = f'LI_30s({vn}) decoded from S (held out, far right axis)'
            if dec_res is not None:
                r = dec_res[(dec_res.method == method) & (dec_res.target == tgt) & (dec_res.scheme == f'{g}>{g}')
                            & (dec_res.worm == name)]
                if len(r):
                    lab += f": r = {r.iloc[0]['r']:.2f} (p = {r.iloc[0]['p_r']:.3f})"
            b.plot([], [], c='k', lw=1.1, ls='--', label=lab)
    if var in ('vel_lp', 'head_curv_lp'):
        b.axhline(0, c='k', lw=0.4)
    b.set_ylabel(vu, fontsize=8)
    b.set_xlabel('time from encounter (s)')
    b.legend(fontsize=7, loc='upper left', ncol=3)

    c = fig.add_subplot(gs[2, 0])
    nul = coup['nulls'].get(sm.pkey(name, 'leaky', var))
    if nul is not None:
        c.hist(nul[np.isfinite(nul)] / sc, bins=30, color='0.75')
    c.axvline(e1['sd_beh'] / sc, c=col, lw=2.5)
    c.set_xlabel('sd_beh (√ explained var.)')
    c.set_title(f"M1({vn}) vs shift null: p = {e1['p_sd_beh']:.3f}", fontsize=9)

    d = fig.add_subplot(gs[2, 1])
    bt = sm.budget_table(enc, worms, method, 'leaky', var).loc[name]
    bottom = 0
    for k_, cc in (('behaviour', '#d95f02'), ('residual', '#bdbdbd'), ('noise', '#636363'), ('slow_drift', '#deebf7')):
        d.bar(0, bt[k_], bottom=bottom, color=cc, label=k_.replace('_', ' '), width=0.5)
        bottom += bt[k_]
    d.set_xlim(-0.6, 1.6)
    d.set_xticks([])
    d.set_ylabel('var(S)')
    d.legend(fontsize=7, loc='upper right')
    d.set_title(f"variance budget: {100 * bt['frac_behaviour']:.0f}% {vn}", fontsize=9)

    e = fig.add_subplot(gs[2, 2])
    L = coup['kernels']['lags_s']
    if var == 'vel_lp':
        e.plot(L, coup['kernels'][f'{name}|filter'] * sm.GAIN_UNIT / sc, c=col, lw=1.8, label='M2 kernel')
    e.plot(L, coup['kernels'][sm.pkey(name, 'leaky', var)] * sm.GAIN_UNIT / sc, c='k', lw=1.2, ls='--',
           label=f'M1 (τ = {tau:g} s)')
    e.axhline(0, c='k', lw=0.4)
    e.axvline(0, c='k', lw=0.4)
    e.set_xlim(L[0], L[-1])
    e.set_xlabel(f'lag (s): {vn} before the signal →')
    e.set_ylabel(f'ΔS per 0.01 {vu} per s', fontsize=8)
    e.legend(fontsize=7)
    e.set_title(f'kernel: how past {vn} builds the signal', fontsize=9)

    f = fig.add_subplot(gs[2, 3])
    lags, sl = sm.slope_vs_lag(T, var)
    f.plot(lags, sl / sc, c=col, lw=1.6)
    i_ = int(np.nanargmax(np.abs(sl))) if np.isfinite(sl).any() else 0
    ttl = f'gain vs lag: best {sl[i_] / sc:.3f} at {lags[i_]:g} s'
    if var == 'vel_lp':
        gr = coup['gain'][coup['gain'].worm == name].iloc[0]
        if np.isfinite(gr.get('null95', np.nan)):
            f.axhspan(-gr['null95'] / sc, gr['null95'] / sc, color='0.85', zorder=0)
            ttl += f" (p = {gr['p']:.3f}); grey = null"
    f.axhline(0, c='k', lw=0.4)
    f.set_xlim(lags[0], lags[-1])
    f.set_xlabel(f'lag (s): {vn} before the signal →')
    f.set_ylabel(f'ΔS per SD of {vn}')
    f.set_title(ttl, fontsize=8)

    h = fig.add_subplot(gs[3, 0])
    m = np.isfinite(li) & np.isfinite(y)
    h.scatter(li[m], y[m], s=3, c=col, alpha=0.3)
    if m.sum() > 10:
        bb = np.polyfit(li[m], y[m], 1)
        xx = np.linspace(np.nanmin(li), np.nanmax(li), 10)
        h.plot(xx, np.polyval(bb, xx), c='k', lw=1.5, label=f'r = {_corr(y, li):.2f}')
    h.set_xlabel(f'LI_{tau:g}s({vn})')
    h.set_ylabel('S')
    h.legend(fontsize=7)
    if ylim is not None:
        h.set_ylim(*ylim)
    if win is not None:
        evs = EVENT_SETS[var]
        es = [EVENT_SHORT[e] for e in evs]
        panels = [(evs[0], 'onset', 1, 'RdBu_r', f'S, {es[0]} onsets'),
                  (evs[0], 'onset', 2, 'PuOr_r' if var in ('vel_lp', 'head_curv_lp') else 'viridis',
                   f'{vn}, {es[0]} onsets'),
                  (evs[1], 'onset', 1, 'RdBu_r', f'S, {es[1]} onsets') if len(evs) > 1 else
                  (evs[0], 'offset', 1, 'RdBu_r', f'S, {es[0]} offsets')]
        for j, (ev, al, idx, cmap, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[3, j + 1])
            k = f'{name}|{ev}|{al}'
            if k not in win:
                ax.set_axis_off()
                continue
            rel, Sw, Vw = win[k]
            X = Sw if idx == 1 else Vw
            if idx == 1:
                with _quiet():
                    X = X - np.nanmean(X[:, (rel >= -20) & (rel <= -5)], 1, keepdims=True)
                lim = abs(ylim[1] - ylim[0]) / 2 if ylim is not None else np.nanpercentile(np.abs(X), 98)
                lo, hi = -lim, lim
            elif cmap == 'viridis':
                lo, hi = 0, np.nanpercentile(X, 98)
            else:
                lim = np.nanpercentile(np.abs(X), 98)
                lo, hi = -lim, lim
            ax.imshow(X, aspect='auto', cmap=cmap, vmin=lo, vmax=hi, extent=[rel[0], rel[-1], len(X), 0],
                      interpolation='nearest')
            ax.axvline(0, c='k', lw=0.6)
            ax.set_title(f'{ttl} (n = {len(X)})', fontsize=9)
            ax.set_xlabel(f'time from {al} (s)')
            ax.set_ylabel('events' if j == 0 else '')
    return fig


def recovery_check(worms: dict, name: str = None, taus=(10.0, 30.0, 60.0), gain: float = 0.3, noise_sd: float = 0.3,
                   seed: int = 0) -> pd.DataFrame:
    """Simulate S = g · LI_τ(v) + white noise on a real velocity trace (g per GAIN_UNIT, ΔR/R units) and refit M1:
    the fitted τ and gain should come back close to the truth."""
    rng = np.random.default_rng(seed)
    name = name or nd.by_group(worms, 'g5ht')[0]
    T0 = sm.signal_table(worms[name])
    v, dt = T0['vel_lp'].to_numpy(float), worms[name]['dt']
    rows = []
    for tau in taus:
        x = nd.leaky_integral(v, dt, tau)
        y = gain / sm.GAIN_UNIT * x
        y = y + rng.normal(0, noise_sd * np.nanstd(y), y.size)
        T = T0.copy()
        T['y'] = y - np.nanmean(y)
        r = sm.encode_worm(T, 'leaky', n_shift=5)[0]
        rows.append({'true_tau': tau, 'fit_tau': r['tau'], 'true_gain': gain, 'fit_gain': r['gain'],
                     'cv_r2': r['frac_beh']})
    return pd.DataFrame(rows)



# ----------------------------------------------------------------------------- every behaviour variable vs S
def _rank(x):
    from scipy.stats import rankdata
    r = np.full(x.size, np.nan)
    m = np.isfinite(x)
    r[m] = rankdata(x[m])
    return r


def _best_over(y, xs, sh):
    """max |corr| over the candidate traces ``xs`` (list), for y and for each circular shift of y: (r at the best
    candidate, its index, null of the max |r|)."""
    rs = np.array([_corr(y, x) for x in xs])
    i = int(np.nanargmax(np.abs(rs))) if np.isfinite(rs).any() else 0
    null = np.array([np.nanmax(np.abs([_corr(np.roll(y, s), x) for x in xs])) for s in sh])
    return rs[i], i, null


def variable_correlations(worms: dict, variables=None, max_lag_s: float = 60.0, lag_step_s: float = 4.0,
                          n_shift: int = 200, seed: int = 0) -> pd.DataFrame:
    """S against each behaviour variable, independently, per worm. Three measures, each as Pearson r and Spearman ρ
    (Spearman = Pearson on ranks), each with a circular-shift null (S rolled ≥ 60 s; nulls for the best-lag and
    best-τ measures take the same max over candidates, so the search is accounted for):
      lag0      the variable at the same time
      best_lag  the variable shifted by L ∈ ±max_lag_s (positive L = behaviour before the signal)
      best_tau  the variable's leaky integral LI_τ, τ ∈ TAUS[1:]"""
    import warnings as _w
    rng = np.random.default_rng(seed)
    variables = list(variables or nd.BEHAVIOUR_VARS)
    lags = np.arange(-max_lag_s, max_lag_s + 1e-9, lag_step_s)
    rows = []
    for n, W in worms.items():
        T = sm.signal_table(W)
        y, dt = T['y'].to_numpy(float), W['dt']
        sh = _shifts(y.size, dt, n_shift, rng)
        for v in variables:
            x = T[v].to_numpy(float)
            if np.isfinite(x).sum() < 30:
                continue
            cand = {'lag0': ([x], [0.0]),
                    'best_lag': ([pd.Series(x).shift(int(round(L / dt))).to_numpy() for L in lags], list(lags)),
                    'best_tau': ([nd.leaky_integral(x, dt, t) for t in TAUS[1:]], list(TAUS[1:]))}
            for meas, (xs, labs) in cand.items():
                r = {'worm': n, 'group': W['group'], 'var': v, 'measure': meas}
                with _w.catch_warnings():
                    _w.simplefilter('ignore', RuntimeWarning)
                    for kind, yy, XX in (('pearson', y, xs), ('spearman', _rank(y), [_rank(a) for a in xs])):
                        val, i, null = _best_over(yy, XX, sh)
                        null = null[np.isfinite(null)]
                        r[kind] = val
                        r[f'{kind}_at'] = labs[i]
                        r[f'p_{kind}'] = (1 + np.sum(null >= abs(val))) / (1 + null.size) if null.size else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def variable_summary(vt: pd.DataFrame) -> pd.DataFrame:
    """Per group, variable and measure: mean Pearson r and Spearman ρ, how many worms are positive (with a
    two-sided sign test) and how many beat their own null."""
    from scipy.stats import binomtest
    rows = []
    for (g, v, meas), x in vt.groupby(['group', 'var', 'measure'], sort=False):
        x = x.dropna(subset=['pearson'])
        k, n = int((x.pearson > 0).sum()), len(x)
        rows.append({'group': g, 'variable': nd.BEHAVIOUR_VARS.get(v, v), 'measure': meas,
                     'mean_pearson': x.pearson.mean(), 'mean_spearman': x.spearman.mean(),
                     'n_pos': f'{k}/{n}', 'sign_p': binomtest(k, n).pvalue if n else np.nan,
                     'n_sig_pearson': int((x.p_pearson < 0.05).sum()), 'n_sig_spearman': int((x.p_spearman < 0.05).sum()),
                     'median_at': x.pearson_at.median()})
    return pd.DataFrame(rows).set_index(['variable', 'measure', 'group'])


def load_variable_correlations(worms: dict, n_shift: int = 200) -> pd.DataFrame:
    """``VARCORR_CSV`` (written by the Slurm normalization job) plus, for any ``nd.BEHAVIOUR_VARS`` variable missing
    from it (e.g. pumping added after the last run), ``variable_correlations`` computed here on the worms that have
    the variable. Rerun the job to get every variable from one run."""
    vt = pd.read_csv(VARCORR_CSV) if os.path.exists(VARCORR_CSV) else pd.DataFrame(columns=['var'])
    missing = [v for v in nd.BEHAVIOUR_VARS if v not in set(vt['var'])]
    for v in missing:
        have = {n: W for n, W in worms.items() if np.isfinite(W['D'][v]).sum() >= 30}
        if have:
            print(f'[variable correlations] {v} not in {os.path.basename(VARCORR_CSV)}: computing it for {list(have)}')
            vt = pd.concat([vt, variable_correlations(have, variables=[v], n_shift=n_shift)], ignore_index=True)
    return vt


def variable_hexbin_figure(worms: dict, method: str = 'z_pooled', tau: float = None, figsize=None):
    """Rows = groups, columns = behaviour variables: density of S (pooled units) against the variable (or its
    leaky integral over ``tau`` s), all worms of the group pooled, shared axes within a column. Pearson r and
    Spearman ρ of the pooled points on each panel (per-worm statistics are in ``variable_correlations``)."""
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    sc = sm.scales(worms, method)
    V = list(nd.BEHAVIOUR_VARS)
    figsize = figsize or (3.4 * len(V), 7.5)
    data = {g: {v: ([], []) for v in V} for g in nd.GROUPS}
    for n, W in worms.items():
        T = sm.signal_table(W)
        y = T['y'].to_numpy(float) / sc[n]
        for v in V:
            x = T[v].to_numpy(float)
            if tau:
                x = nd.leaky_integral(x, W['dt'], tau)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() == 0:                      # worm without this variable (e.g. no pumps.csv)
                continue
            data[W['group']][v][0].append(x[m])
            data[W['group']][v][1].append(y[m])
    fig, axes = plt.subplots(len(nd.GROUPS), len(V), figsize=figsize, squeeze=False)
    allS = np.concatenate([np.concatenate(data[g][v][1]) for g in nd.GROUPS for v in V[:1] if data[g][v][1]])
    ylim = np.nanpercentile(allS, [0.5, 99.5])
    for j, v in enumerate(V):
        parts = [np.concatenate(data[g][v][0]) for g in nd.GROUPS if data[g][v][0]]
        xlim = np.nanpercentile(np.concatenate(parts), [0.5, 99.5]) if parts else (0.0, 1.0)
        for i, g in enumerate(nd.GROUPS):
            ax = axes[i, j]
            if not data[g][v][0]:
                ax.text(0.5, 0.5, f'{g}: no {nd.BEHAVIOUR_VARS[v]} data', transform=ax.transAxes, ha='center',
                        va='center', fontsize=8, color='0.5')
                ax.set_axis_off()
                continue
            x, y = np.concatenate(data[g][v][0]), np.concatenate(data[g][v][1])
            ax.hexbin(x, y, gridsize=35, extent=(*xlim, *ylim), cmap='Greens' if g == 'g5ht' else 'Purples',
                      mincnt=1, bins='log')
            r, rho = np.corrcoef(x, y)[0, 1], spearmanr(x, y).correlation
            ax.text(0.02, 0.97, f'r = {r:.2f}\nρ = {rho:.2f}\nn = {len(data[g][v][0])} worms', transform=ax.transAxes, va='top', fontsize=8,
                    bbox=dict(fc='w', ec='none', alpha=0.7))
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            if i == len(nd.GROUPS) - 1:
                lab = nd.BEHAVIOUR_UNITS[v]
                ax.set_xlabel(f'LI_{tau:g}s of {lab}' if tau else lab, fontsize=8)
            if j == 0:
                ax.set_ylabel(f'{g}\nS [{nd.METHOD_LABELS[method]}]', fontsize=8)
            if i == 0:
                ax.set_title(nd.BEHAVIOUR_VARS[v], fontsize=10)
    fig.suptitle('S against each behaviour variable' + (f' (integrated over {tau:g} s)' if tau else ' (same time)') +
                 '; pooled points, so r/ρ here mix worms: see the per-worm table', fontsize=10)
    fig.tight_layout()
    return fig


def variable_curves(worms: dict, max_lag_s: float = 60.0, lag_step_s: float = 2.0) -> pd.DataFrame:
    """Per worm and variable: Pearson r of S with the variable shifted by each lag, and with its leaky integral
    at each τ (no nulls; for the curves)."""
    rows = []
    lags = np.arange(-max_lag_s, max_lag_s + 1e-9, lag_step_s)
    for n, W in worms.items():
        T = sm.signal_table(W)
        y, dt = T['y'].to_numpy(float), W['dt']
        for v in nd.BEHAVIOUR_VARS:
            x = T[v].to_numpy(float)
            if np.isfinite(x).sum() < 30:
                continue
            for L in lags:
                rows.append({'worm': n, 'group': W['group'], 'var': v, 'axis': 'lag', 'x': L,
                             'r': _corr(y, pd.Series(x).shift(int(round(L / dt))).to_numpy())})
            for t in TAUS:
                rows.append({'worm': n, 'group': W['group'], 'var': v, 'axis': 'tau', 'x': t,
                             'r': _corr(y, nd.leaky_integral(x, dt, t))})
    return pd.DataFrame(rows)


def variable_curves_figure(cur: pd.DataFrame, axis: str = 'tau', plot_individuals=True, figsize=None, fill_between=False):
    """One panel per variable: r(S, variable) against lag or integration τ; thin = worms, thick = group mean ± SEM.
    All panels share y."""
    import matplotlib.pyplot as plt
    V = list(nd.BEHAVIOUR_VARS)
    fig, axes = plt.subplots(1, len(V), figsize=figsize or (3.4 * len(V), 3.8), sharey=True)
    C = cur[cur.axis == axis]
    for ax, v in zip(axes, V):
        x = C[C['var'] == v]
        for g in nd.GROUPS:
            q = x[x.group == g]
            if q.empty:                           # no worm of this group has the variable (e.g. pumping)
                continue
            lab = f'{g} (n = {q.worm.nunique()})'
            if plot_individuals:
                for _, w in q.groupby('worm'):
                    ax.plot(w.x, w.r, c=nd.GROUP_COLORS[g], lw=0.6, alpha=0.4)
            m = q.groupby('x').r
            if g=='gfp':
                sc = 1
            else:
                sc = 1
            if not fill_between:
                ax.errorbar(m.mean().index, m.mean(), m.sem(), c=nd.GROUP_COLORS[g], lw=2, marker='o' if axis == 'tau'
                            else None, ms=3, capsize=2, label=lab)
            else:
                xx = m.mean().index
                y = m.mean()
                yerr = m.sem()
                color = nd.GROUP_COLORS[g]
                ax.plot(xx, y/sc, c=color, lw=2, marker='o' if axis == 'tau' else None, ms=3, label=lab)
                ax.fill_between(xx, y/sc - yerr, y/sc + yerr, color=color, alpha=0.3, edgecolor='none')
        ax.axhline(0, c='k', lw=0.6)
        if axis == 'tau':
            ax.set_xscale('symlog', linthresh=2)
            ticks = sorted(C.x.unique())
            ax.set_xticks(ticks, [f'{t:g}' for t in ticks], fontsize=11)
            ax.tick_params(axis='x', labelrotation=90)
            ax.set_xlabel('integration τ (s)')
        else:
            ax.axvline(0, c='k', lw=0.5)
            ax.set_xlabel('lag (s): behaviour before the signal →')
        ax.set_xlim(C.x.min(), C.x.max())
        ax.set_title(nd.BEHAVIOUR_VARS[v], fontsize=10)
    axes[0].set_ylabel('Pearson r with S')
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- the sign question
def sign_figure(worms: dict, enc: pd.DataFrame, tau: float = 30.0, method: str = 'z_pooled', figsize=(18, 4.4)):
    """Why centring S is safe and what the sign of a correlation means.
    (a) r(S_raw, LI_τ(v)) vs r(S_centred, LI_τ(v)) per worm: identical (centring only moves the baseline).
    (b) raw S (ΔR/R, not centred) per worm: far above 0, so drops below the mean are real decreases, not clipping.
    (c) raw S in bins of LI_τ(v), each worm in absolute ΔR/R: the level rises with forward and falls with reverse
        movement while staying far from 0.
    (d) the direction split M1-split: g_fwd (forward speed) vs g_rev (reverse speed) per worm. Direction-coding
        (S up going forward, down reversing) = g_fwd > 0, g_rev < 0; movement-coding = both of the same sign
        (both < 0: S drops with any movement, i.e. it is high while the worm is still)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=figsize, gridspec_kw={'width_ratios': [1, 1.4, 1.4, 1]})
    raws, labs, cols = [], [], []
    for n, W in worms.items():
        T = sm.signal_table(W)
        x = nd.leaky_integral(T['vel_lp'].to_numpy(float), W['dt'], tau)
        r_raw, r_c = _corr(T['y_raw'].to_numpy(float), x), _corr(T['y'].to_numpy(float), x)
        ax[0].scatter(r_raw, r_c, c=nd.GROUP_COLORS[W['group']], s=22)
        y = T['y_raw'].to_numpy(float)
        raws.append(y[np.isfinite(y)])
        labs.append(n)
        cols.append(nd.GROUP_COLORS[W['group']])
        e = np.nanpercentile(x, [2, 98])
        edges = np.linspace(*e, 9)
        b = np.digitize(x, edges) - 1
        mu = [np.nanmean(y[b == i]) if (b == i).sum() >= 10 else np.nan for i in range(len(edges) - 1)]
        ax[2].plot(0.5 * (edges[1:] + edges[:-1]) * 1000, mu, c=nd.GROUP_COLORS[W['group']], marker='o', ms=3, lw=1)
    lim = [-1, 1]
    ax[0].plot(lim, lim, c='k', lw=0.6, ls='--')
    ax[0].set_xlim(*lim)
    ax[0].set_ylim(*lim)
    ax[0].set_xlabel(f'r(raw S, LI_{tau:g}s(v))')
    ax[0].set_ylabel(f'r(centred S, LI_{tau:g}s(v))')
    ax[0].set_title('(a) centring does not change r', fontsize=9)
    bp = ax[1].boxplot(raws, vert=True, patch_artist=True, showfliers=False, widths=0.6)
    for patch, c in zip(bp['boxes'], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.5)
    ax[1].axhline(0, c='k', lw=0.8)
    ax[1].set_xticks(range(1, len(labs) + 1), labs, rotation=70, fontsize=7)
    ax[1].set_ylabel('raw S (ΔR/R level, not centred)')
    ax[1].set_ylim(min(0, np.min([np.min(r) for r in raws])) - 0.05, None)
    ax[1].set_title('(b) raw S never approaches 0', fontsize=9)
    ax[2].axvline(0, c='k', lw=0.5)
    ax[2].set_xlabel(f'LI_{tau:g}s(v) (µm/s): ← reversing | forward →')
    ax[2].set_ylabel('mean raw S (ΔR/R)')
    ax[2].set_ylim(0, None)
    ax[2].set_title('(c) raw level vs integrated velocity', fontsize=9)
    E = sm.rescale(enc[enc.model == 'split'], worms, method)
    for g in nd.GROUPS:
        e = E[E.group == g]
        ax[3].scatter(e.g_fwd, e.g_rev, c=nd.GROUP_COLORS[g], s=24, label=g)
    ax[3].axhline(0, c='k', lw=0.6)
    ax[3].axvline(0, c='k', lw=0.6)
    m = 1.1 * np.nanmax(np.abs(E[['g_fwd', 'g_rev']].to_numpy())) if len(E) else 1.0
    ax[3].set_xlim(-m, m)                            # symmetric, so every quadrant is visible
    ax[3].set_ylim(-m, m)
    for (x_, y_, ha, va, txt) in ((0.98, 0.02, 'right', 'bottom', 'direction:\nup fwd, down rev'),
                                  (0.98, 0.98, 'right', 'top', 'up with any\nmovement'),
                                  (0.02, 0.02, 'left', 'bottom', 'down with any movement\n(high when still)'),
                                  (0.02, 0.98, 'left', 'top', 'direction,\ninverted')):
        ax[3].text(x_, y_, txt, transform=ax[3].transAxes, ha=ha, va=va, fontsize=7, color='0.35')
    ax[3].set_xlabel('g_fwd (ΔS per 0.01 mm/s forward)')
    ax[3].set_ylabel('g_rev (ΔS per 0.01 mm/s reverse)')
    ax[3].legend(fontsize=7, loc='center left')
    ax[3].set_title('(d) direction or speed? (pooled units)', fontsize=9)
    fig.tight_layout()
    return fig


def state_dsdt(worms: dict, method: str = 'z_pooled', deriv_s: float = 8.0) -> pd.DataFrame:
    """Per worm and state (forward / pause / reverse from vel_lp): mean dS/dt (``method`` units per s) over the
    frames in that state, and the mean S level relative to the worm mean."""
    from ..common.signals import savgol as _savgol
    sc = sm.scales(worms, method)
    rows = []
    for n, W in worms.items():
        T = sm.signal_table(W)
        y = T['y'].to_numpy(float) / sc[n]
        d = _savgol(y, int(round(deriv_s / W['dt'])), W['dt'], deriv=1)
        for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
            m = (T['state'].to_numpy() == k) & np.isfinite(d)
            rows.append({'worm': n, 'group': W['group'], 'state': name, 'frac_time': m.mean(),
                         'dsdt': d[m].mean() if m.sum() >= 10 else np.nan,
                         'level': np.nanmean(y[m]) if m.sum() >= 10 else np.nan})
    return pd.DataFrame(rows)


def state_dsdt_figure(sd: pd.DataFrame, method: str = 'z_pooled', figsize=(12, 4)):
    """Mean dS/dt and mean S level within each state, per worm (dots) and group (bar ± SEM)."""
    import matplotlib.pyplot as plt
    states = ('forward', 'pause', 'reverse')
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, col, lab in ((axes[0], 'dsdt', f'mean dS/dt [{nd.METHOD_LABELS[method]} per s]'),
                         (axes[1], 'level', f'mean S vs worm mean [{nd.METHOD_LABELS[method]}]')):
        for j, st in enumerate(states):
            for i, g in enumerate(nd.GROUPS):
                v = sd[(sd.state == st) & (sd.group == g)][col].dropna()
                x0 = j + (i - 0.5) * 0.38
                ax.bar(x0, v.mean(), 0.34, yerr=v.sem(), color=nd.GROUP_COLORS[g], alpha=0.55, capsize=3,
                       label=g if j == 0 else None)
                ax.scatter(np.full(len(v), x0) + np.linspace(-0.08, 0.08, len(v)), v, c='k', s=8, zorder=3)
        ax.axhline(0, c='k', lw=0.6)
        ax.set_xticks(range(len(states)), states)
        ax.set_xlim(-0.6, len(states) - 0.4)
        ax.set_ylabel(lab, fontsize=8)
        ax.legend(fontsize=7)
    axes[0].set_title('how fast the signal changes in each state', fontsize=9)
    axes[1].set_title('where the signal sits in each state', fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- phase of the S oscillation
PHASE_VARS = ('vel_lp', 'speed_lp', 'head_curv_lp', 'head_move', 'pump_lp')


def phase_tables(worms: dict, group: str) -> dict:
    """{worm: D with ``cycle``} for one group (cycle recomputed from the cached band-pass phase as in
    ``signal_behavior.prepare``)."""
    out = {}
    for n in nd.by_group(worms, group):
        D = worms[n]['D'].copy()
        ph = D.phase.to_numpy()
        with np.errstate(invalid='ignore'):
            wrap = np.r_[False, (ph[:-1] > np.pi / 2) & (ph[1:] < -np.pi / 2)]
        D['cycle'] = np.cumsum(wrap | np.r_[False, np.isnan(ph[:-1]) & np.isfinite(ph[1:])])
        D.attrs.update(dt=worms[n]['dt'], t_enc=worms[n]['t_enc'],         # what signal_behavior's titles read
                       **{k: nd.PREP[k] for k in ('signal', 'window', 'smooth_s', 'v_thresh', 'band_s')})
        out[n] = D
    return out


def cycle_tuning_vars(worms: dict, cols=PHASE_VARS, nbins: int = 16, n_shuffle: int = 500, figsize=None):
    """Behaviour against the cycle phase of S (S band-passed 40–250 s, Hilbert phase: peak → decay → trough →
    rise), sensor (top row) and control (bottom row) with shared y per column. Thin = each worm's mean over its
    cycles, thick = pooled mean ± SEM over all cycles. Last column: forward / pause / reverse fractions. Titles:
    pooled modulation depth vs the circular-shift null (``signal_behavior.phase_tuning_stats_pooled``). Each column
    (curves and stats) uses only the worms that have the variable (pumping: worms with a pumps.csv); n in the title.
    Returns (fig, stats per group)."""
    import matplotlib.pyplot as plt
    from . import signal_behavior as sb
    edges = np.linspace(-np.pi, np.pi, nbins + 1)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    allc = list(cols) + ['is_forward', 'is_pause', 'is_reverse']
    figsize = figsize or (3.6 * (len(cols) + 1), 7.5)
    fig, axes = plt.subplots(len(nd.GROUPS), len(cols) + 1, figsize=figsize, squeeze=False, sharex=True)
    stats = {}
    seen = {c: [] for c in cols}                     # every plotted value per column, for robust shared y-limits
    for i, g in enumerate(nd.GROUPS):
        Ds = phase_tables(worms, g)
        Ds = {k: D for k, D in Ds.items() if np.isfinite(D.phase).sum() > 100}
        if not Ds:
            continue
        has = {c: {k: D for k, D in Ds.items() if np.isfinite(D[c]).sum() > 30} for c in allc}
        st = [sb.phase_tuning_stats_pooled(has[c], cols=(c,), n_shuffle=n_shuffle) for c in allc if has[c]]
        stats[g] = pd.concat(st) if st else pd.DataFrame()
        for j, c in enumerate(list(cols) + ['states']):
            ax = axes[i, j]
            series = [('is_forward', '#2c7bb6'), ('is_pause', '#999999'), ('is_reverse', '#d7191c')] if c == 'states' \
                else [(c, nd.GROUP_COLORS[g])]
            if c != 'states' and not has[c]:
                ax.text(0.5, 0.5, f'no {nd.BEHAVIOUR_VARS[c]} data', transform=ax.transAxes, ha='center',
                        va='center', fontsize=8, color='0.5')
                ax.set_title(f'{g}: {nd.BEHAVIOUR_VARS[c]} (n = 0)', fontsize=8)
                ax.set_xticks(*sb.PHASE_TICKS)
                ax.set_xlim(-np.pi, np.pi)
                continue
            for cc, colr in series:
                tabs = {k: sb._cycle_table(D, cc, nbins) for k, D in has[cc].items()}
                m = pd.concat(tabs.values(), ignore_index=True)
                mu, se = m.mean().to_numpy(), m.sem().to_numpy()
                if c != 'states':
                    for t in tabs.values():
                        ax.plot(ctr, t.mean().to_numpy(), c=colr, lw=0.6, alpha=0.4)
                        seen[c].append(t.mean().to_numpy())
                    seen[c] += [mu - se, mu + se]
                ax.fill_between(ctr, mu - se, mu + se, color=colr, alpha=0.25, lw=0)
                ax.plot(ctr, mu, c=colr, lw=2, label=cc.replace('is_', '') if c == 'states' else None)
            if c in stats[g].index:
                s_ = stats[g].loc[c]
                ax.set_title(f"{g}: {nd.BEHAVIOUR_VARS[c]} (n = {len(has[c])})\ndepth {s_.depth:.3g} (null95 "
                             f"{s_.null_95:.3g}, p = {s_.p_shift:.3f}), max at {s_.preferred_phase}", fontsize=8)
            elif c == 'states':
                ax.set_title(f'{g}: states', fontsize=8)
                ax.set_ylim(0, 1)
                ax.legend(fontsize=7)
            if c in ('vel_lp', 'head_curv_lp'):
                ax.axhline(0, c='k', lw=0.5)
            ax.set_xticks(*sb.PHASE_TICKS)
            ax.set_xlim(-np.pi, np.pi)
    for j in range(len(cols)):                       # shared y per column: pooled bands + 5–95% of the worm lines
        v = np.concatenate(seen[cols[j]]) if seen[cols[j]] else np.array([0.0, 1.0])
        v = v[np.isfinite(v)] if np.isfinite(v).any() else np.array([0.0, 1.0])
        lo, hi = np.nanpercentile(v, [5, 95])
        pad = 0.15 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        for i in range(len(nd.GROUPS)):
            axes[i, j].set_ylim(lo, hi)
        axes[-1, j].set_ylabel('')
        axes[0, j].set_ylabel(nd.BEHAVIOUR_UNITS[cols[j]], fontsize=8)
    fig.suptitle('behaviour across the cycle of the slow S oscillation (phase 0 = peak of S); y-limits fit the pooled '
                 'bands, so a few single-worm lines (thin) can run off the axis', fontsize=10)
    fig.tight_layout()
    return fig, stats


def setpoint_recovery_check(worms: dict, name: str = None, mu_fwd: float = 1.0, mu_rev: float = -1.5,
                            tau: float = 30.0, noise_sd: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """Simulate S relaxing toward a state set point (μ_fwd, 0 at pause, μ_rev, time constant τ) on a real state
    sequence, add noise, refit M4a: τ and the set points should come back."""
    rng = np.random.default_rng(seed)
    name = name or nd.by_group(worms, 'g5ht')[0]
    T = sm.signal_table(worms[name])
    dt = worms[name]['dt']
    y = mu_fwd * nd.leaky_integral(T['is_forward'].to_numpy(float), dt, tau) + \
        mu_rev * nd.leaky_integral(T['is_reverse'].to_numpy(float), dt, tau)
    y = y + rng.normal(0, noise_sd * np.nanstd(y), y.size)
    T['y'] = y - np.nanmean(y)
    r = sm.encode_worm(T, 'setpoint', n_shift=5)[0]
    return pd.DataFrame([{'true_tau': tau, 'fit_tau': r['tau'], 'true_mu_fwd': mu_fwd, 'fit_mu_fwd': r['mu_fwd'],
                          'true_mu_rev': mu_rev, 'fit_mu_rev': r['mu_rev'], 'cv_r2': r['frac_beh']}])


def phase_plane_vars(worms: dict, cols=PHASE_VARS, method: str = 'z_pooled', nbins: int = 10, min_count: int = 8,
                     figsize=None):
    """The (S, dS/dt) phase plane of ``signal_behavior.phase_plane`` for every behaviour variable: rows = groups,
    columns = variables, colour = mean of the variable in each (S, dS/dt) bin over all worms of the group (S in
    ``method`` units; bins with fewer than ``min_count`` volumes blank). One colour scale per column, shared by
    both groups. Upper half = S rising, lower half = S decaying; the trajectory runs clockwise. A variable only some
    worms have (pumping) is averaged over those worms (n in the title); a group with none gets a blank panel."""
    import matplotlib.pyplot as plt
    sc = sm.scales(worms, method)
    figsize = figsize or (3.6 * len(cols), 8)
    data, nw = {}, {}
    for g in nd.GROUPS:
        nw.update({(g, c): sum(np.isfinite(worms[n]['D'][c]).any() for n in nd.by_group(worms, g)) for c in cols})
        X, Y, V = [], [], {c: [] for c in cols}
        for n in nd.by_group(worms, g):
            D = worms[n]['D']
            X.append((D.S_s.to_numpy(float) - np.nanmean(D.S)) / sc[n])
            Y.append(D.dS.to_numpy(float) / sc[n])
            for c in cols:
                V[c].append(D[c].to_numpy(float))
        data[g] = (np.concatenate(X), np.concatenate(Y), {c: np.concatenate(v) for c, v in V.items()})
    fig, axes = plt.subplots(len(nd.GROUPS), len(cols), figsize=figsize, squeeze=False, layout='constrained')
    means = {}
    for i, g in enumerate(nd.GROUPS):
        x, y, V = data[g]
        ok = np.isfinite(x) & np.isfinite(y)
        xe = np.linspace(*np.nanpercentile(x[ok], [1, 99]), nbins + 1)
        ym = np.nanpercentile(np.abs(y[ok]), 99)
        ye = np.linspace(-ym, ym, nbins + 1)
        for c in cols:
            m = ok & np.isfinite(V[c])
            cnt, _, _ = np.histogram2d(x[m], y[m], [xe, ye])
            tot, _, _ = np.histogram2d(x[m], y[m], [xe, ye], weights=V[c][m])
            with np.errstate(all='ignore'):
                means[(g, c)] = (xe, ye, np.where(cnt >= min_count, tot / cnt, np.nan))
    for j, c in enumerate(cols):
        vals = np.concatenate([means[(g, c)][2][np.isfinite(means[(g, c)][2])] for g in nd.GROUPS])
        signed = c in ('vel_lp', 'head_curv_lp')
        if signed:
            lim = np.nanpercentile(np.abs(vals), 98) if vals.size else 1
            kw = dict(cmap='coolwarm', vmin=-lim, vmax=lim)
        else:
            kw = dict(cmap='viridis', **(dict(vmin=np.nanpercentile(vals, 2), vmax=np.nanpercentile(vals, 98))
                                         if vals.size else dict(vmin=0, vmax=1)))
        for i, g in enumerate(nd.GROUPS):
            ax = axes[i, j]
            xe, ye, M = means[(g, c)]
            im = ax.pcolormesh(xe, ye, M.T, shading='flat', **kw)
            ax.axhline(0, c='k', lw=0.6, ls='--')
            ax.set_xlim(xe[0], xe[-1])
            ax.set_ylim(ye[0], ye[-1])
            if i == len(nd.GROUPS) - 1:
                ax.set_xlabel(f'S (smoothed) [{nd.METHOD_LABELS[method]}]', fontsize=8)
            if j == 0:
                ax.set_ylabel(f'{g}\ndS/dt (per s)', fontsize=8)
            ax.set_title(f'{g}: mean {nd.BEHAVIOUR_VARS[c]}' + (f' (n = {nw[(g, c)]})' if c not in nd.CORE_BEHAVIOUR_VARS
                                                               else ''), fontsize=9)
            if not nw[(g, c)]:
                ax.text(0.5, 0.5, f'no {nd.BEHAVIOUR_VARS[c]} data', transform=ax.transAxes, ha='center',
                        va='center', fontsize=8, color='0.5')
        fig.colorbar(im, ax=axes[:, j].tolist(), fraction=0.05, label=nd.BEHAVIOUR_UNITS[c])
    fig.suptitle('behaviour in the (S, dS/dt) phase plane: upper half = S rising, lower half = S decaying '
                 '(each group on its own S range; colour scale shared per variable)', fontsize=10)
    return fig
