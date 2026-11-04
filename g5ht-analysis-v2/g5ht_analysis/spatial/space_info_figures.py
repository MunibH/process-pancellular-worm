"""Figures for ``space_info.py`` (one per notebook figure). Conventions: sensor green, GFP purple, grey = null,
anterior at the top of kymographs, time on x. Every function returns a Figure."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import space_info as si
from . import spatiotemporal as st
from . import spatiotemporal_figures as stf

GC, GLAB, NULL_C = stf.GC, stf.GLAB, stf.NULL_C
TLAB = {'vel_lp': 'velocity', 'speed_lp': 'speed', 'is_reverse': 'P(reverse) (old labels)', 'vel_fut': 'velocity, next 2–17 s',
        'is_reverse2': 'P(reverse)', 'is_forward2': 'P(forward)', 'is_pause2': 'P(pause)',
        'rev_onset10': 'reversal begins within 10 s', 'fwd_onset10': 'forward begins within 10 s'}
MLAB = {'mean': 'level (mean)', 'proj': 'best fixed weighting (proj)', 'mean+bands': 'level + bands'}
for k in si.KS:
    MLAB[f'mean+modes{k}'] = f'level + {k} mode{"s" if k > 1 else ""}'
    MLAB[f'proj+modes{k}'] = f'proj + {k} mode{"s" if k > 1 else ""}'
CM = 'RdBu_r'


def _kymo(ax, K, t, x, lim, cmap=CM):
    return ax.imshow(K.T, aspect='auto', cmap=cmap, vmin=-lim, vmax=lim, extent=[t[0], t[-1], x[-1], x[0]])


# ----------------------------------------------------------------------------- 1. cartoon
def fig_cartoon(toys: dict, figsize=(15, 9)):
    """Three toy kymographs (pure level; level + an extra fixed place; level + a moving pattern), each driving a
    behaviour 8 s later. Rows: kymograph; the level m0 (mean over space); the best fixed weighting p1; the first
    deviation-mode time course c1; the behaviour. The level sees case 1, a fixed weighting sees case 2 as well,
    only the changing pattern (the modes) sees case 3."""
    import matplotlib.pyplot as plt
    kinds = list(toys)
    figsize = (3.8 * len(kinds) + 1, figsize[1])
    fig, ax = plt.subplots(5, len(kinds), figsize=figsize, sharex='col', gridspec_kw=dict(height_ratios=[1.6, 0.7, 0.7, 0.7, 0.7], hspace=0.15, wspace=0.12))
    titles = {'level': 'A. only the level changes\n(one shape, brighter or dimmer)', 'extra_place': 'B. the level + an extra place\n(a second fixed spot lights up)',
              'moving': 'C. the level + a moving pattern\n(a bump travels along the head)',
              'two_places': 'D. two places act with different delays\n(40 µm acts after 4 s, 120 µm after 16 s)'}
    for j, kind in enumerate(kinds):
        d = toys[kind]
        t, x = d['t'], d['x']
        lim = np.nanpercentile(np.abs(d['K']), 98)
        _kymo(ax[0, j], d['K'], t, x, lim)
        ax[0, j].set_title(titles.get(kind, kind), fontsize=10)
        for i, (key, lab, c) in enumerate((('m0', 'm0: the level\n(mean over space)', 'k'), ('p1', 'p1: best fixed\nspatial weighting', '0.4'),
                                           ('c1', 'c1: first\ndeviation mode', '#1b9e77'))):
            ax[i + 1, j].plot(t, d[key], c=c, lw=1)
            if j == 0:
                ax[i + 1, j].set_ylabel(lab, fontsize=8)
            else:
                ax[i + 1, j].tick_params(labelleft=False)
        ax[4, j].plot(t, d['b'], c='#d7191c', lw=1)
        ax[4, j].set_xlabel('time (s)')
        if j == 0:
            ax[4, j].set_ylabel('behaviour', fontsize=8)
            ax[0, j].set_ylabel('A-P (µm)', fontsize=8)
        else:
            ax[4, j].tick_params(labelleft=False); ax[0, j].tick_params(labelleft=False)
        txt = {'level': 'm0 ✓  p1 ✓  modes –', 'extra_place': 'm0 (partly)  p1 ✓  modes ✓',
               'moving': 'm0 ✗  p1 ✓ (reads the position)  modes ✓', 'two_places': 'm0 ✗  p1 ✗  modes ✓'}.get(kind, '')
        ax[4, j].text(0.99, 0.05, 'who can see the behaviour:\n' + txt, transform=ax[4, j].transAxes, ha='right', va='bottom', fontsize=8,
                      bbox=dict(fc='white', ec='0.7', alpha=0.9))
        for a in ax[1:, j]:
            a.axhline(0, c='k', lw=0.4)
    fig.suptitle('what the three descriptions of a kymograph can and cannot see (toy data; the behaviour follows the signal by a few seconds)', fontsize=11)
    return fig


# ----------------------------------------------------------------------------- 2. decomposition
def fig_decomposition(P: dict, sep: dict, res: dict, k: int = 3, figsize=(15, 11)):
    """K_fluc → level β(x)·m0(t) → residual R → the deviation modes v_1..v_k on the A-P axis and their time courses
    c_k(t) over velocity; the reconstruction from level + k modes; the variance share per mode and the stability of
    each mode across the CV folds."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    t, x = P['T']['t'].to_numpy(), P['x']
    W = si.prep_worm(P, sep)
    V0, c0 = res['V0'], res['c0']
    level = st.level_recon(P, sep)
    Kc = P['K_fluc'] - np.nanmean(P['K_fluc'], 0, keepdims=True)
    recon = level + c0[:, :k] @ V0[:, :k].T
    lim = np.nanpercentile(np.abs(Kc[np.isfinite(Kc)]), 98)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(5, 3, figure=fig, width_ratios=[3.2, 0.9, 0.9], height_ratios=[1, 1, 1, 1, 1.2], hspace=0.55, wspace=0.3)
    rows = [(Kc, 'K_fluc(x, t): the kymograph'), (level, 'level β(x)·m0(t): one shape, brighter or dimmer'),
            (W['R'], 'R(x, t) = K_fluc − level: what the level cannot explain'), (recon, f'level + {k} deviation modes: the reconstruction the decoder sees')]
    for i, (M, ttl) in enumerate(rows):
        a = fig.add_subplot(gs[i, 0])
        im = _kymo(a, M, t, x, lim)
        a.set_title(ttl, fontsize=9, loc='left')
        a.set_ylabel('A-P (µm)', fontsize=8)
        a.tick_params(labelbottom=False)
    fig.colorbar(im, ax=fig.axes[:4], fraction=0.015, pad=0.01).set_label(stf.unit('', P).strip(), fontsize=7)
    a = fig.add_subplot(gs[4, 0])
    stf._shade(a, P)
    cols = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
    for j in range(k):
        a.plot(t, c0[:, j], c=cols[j], lw=0.9, label=f'c{j + 1}(t)')
    a.plot(t, W['m0'], c='k', lw=0.8, ls='--', label='m0(t)')
    a.axhline(0, c='k', lw=0.4)
    a.legend(fontsize=7, ncol=k + 1, loc='upper right')
    a.set_ylabel('pooled SD', fontsize=8)
    a.set_xlabel('time (s)')
    a.set_title('mode time courses c_k(t): how much of each shape is present, over the forward / reverse raster', fontsize=9, loc='left')
    a.set_xlim(t[0], t[-1])
    # shapes
    a = fig.add_subplot(gs[0:2, 1])
    for j in range(k):
        a.plot(V0[:, j], x, c=cols[j], lw=1.5, label=f'v{j + 1} ({res["var0"][j]:.0%} of var R)')
    a.plot(sep['beta'] / np.nanmax(np.abs(sep['beta'])), x, c='k', lw=1, ls='--', label='β(x) (level shape)')
    a.axvline(0, c='k', lw=0.4)
    a.invert_yaxis()
    a.set_xlabel('weight', fontsize=8)
    a.set_ylabel('A-P (µm)', fontsize=8)
    a.set_title('spatial shapes', fontsize=9)
    a.legend(fontsize=6, loc='lower right')
    # variance per mode
    a = fig.add_subplot(gs[0:2, 2])
    a.bar(np.arange(1, si.K_MAX + 1) - 0.2, res['var0'], 0.4, color='0.5', label='share of var(R)')
    if 'level_r2' in res:
        a.bar(np.arange(1, si.K_MAX + 1) + 0.2, np.clip(res['level_r2'], 0, 1), 0.4, color='#d95f02', label="R² of c_k from the level's history")
    a.set_xticks(np.arange(1, si.K_MAX + 1)); a.set_xticklabels([f'mode {k}' for k in range(1, si.K_MAX + 1)], fontsize=7)
    a.set_ylabel('fraction', fontsize=8)
    a.set_ylim(0, 1)
    a.legend(fontsize=6, loc='upper right')
    a.set_title('share of var(R) per mode, and how much of each\nmode the level\'s history already predicts', fontsize=8)
    # stability
    a = fig.add_subplot(gs[2:4, 1:])
    stab = res['stability']
    if stab:
        S = np.concatenate(list(stab.values()), 0)          # (n_folds·n_runs, K_MAX)
        for j in range(si.K_MAX):
            a.scatter(np.full(S.shape[0], j + 1) + np.linspace(-0.15, 0.15, S.shape[0]), S[:, j], s=12, c=cols[j % len(cols)])
        a.set_ylim(0, 1.05)
        a.set_xticks(range(1, si.K_MAX + 1)); a.set_xticklabels([f'mode {k}' for k in range(1, si.K_MAX + 1)], fontsize=7)
        a.set_ylabel('|corr| with the all-data shape', fontsize=8)
        a.set_title('mode stability across CV folds (one dot per fold and target)', fontsize=8)
    a = fig.add_subplot(gs[4, 1:])
    ok = np.isfinite(Kc).all(1) & np.isfinite(recon).all(1)
    vt, vl, vr = np.nanvar(Kc[ok]), np.nanvar((Kc - level)[ok]), np.nanvar((Kc - recon)[ok])
    a.bar([0, 1, 2], [1, vl / vt, vr / vt], color=['0.3', '0.5', '0.7'])
    a.set_xticks([0, 1, 2]); a.set_xticklabels(['K_fluc', 'after level', f'after level + {k} modes'], fontsize=8)
    a.set_ylabel('remaining variance', fontsize=8)
    a.set_title('what is left unexplained', fontsize=8, pad=2)
    fig.suptitle(f"{P['name']}: the kymograph as the level plus a few deviation modes  ({st.scale_note(P)})", fontsize=11, y=0.995)
    return fig


# ----------------------------------------------------------------------------- 3. CV setup
def fig_cv_setup(P: dict, sep: dict, res: dict, target='vel_lp', window='causal', figsize=(15, 8)):
    """The decoding set-up for one worm: the block / gap timeline, the lag window, and the feature matrices the
    decoder sees (m0 lags; the mode lags; a surrogate copy of the mode lags) as images."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    t, dt = P['T']['t'].to_numpy(), P['dt']
    T = len(t)
    W = si.prep_worm(P, sep)
    lags_s = si.LAGS[window]
    fl = si.folds(T, dt)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(5, 1, figure=fig, height_ratios=[1.3, 0.5, 1, 1.6, 1.6], hspace=0.6)
    a = fig.add_subplot(gs[0])
    for b, (train, blk) in enumerate(fl):
        y0 = len(fl) - 1 - b
        a.fill_between([t[blk[0]], t[blk[-1]]], y0 + 0.1, y0 + 0.9, color='#fdae61', lw=0)
        a.text(t[blk].mean(), y0 + 0.5, f'test {b + 1}', ha='center', va='center', fontsize=7)
        for s_, e_ in st._runs(train):
            a.fill_between([t[s_], t[e_ - 1]], y0 + 0.1, y0 + 0.9, color='#abd9e9', lw=0)
    a.set_yticks(np.arange(len(fl)) + 0.5); a.set_yticklabels([f'fold {len(fl) - i}' for i in range(len(fl))], fontsize=7)
    a.set_ylim(0, len(fl)); a.set_xlim(t[0], t[-1])
    a.set_title(f'one row per fold: the test block (orange) is predicted by a model trained on the blue frames only; the white {si.GAP_S:.0f} s gaps on each side are used by neither', fontsize=9, loc='left')
    a = fig.add_subplot(gs[1])
    a.hlines(0, -lags_s.max(), -lags_s.min(), color='k', lw=4)
    a.scatter(-lags_s, np.zeros_like(lags_s), c='k', s=12)
    a.axvline(0, c='#d7191c', lw=1.2)
    a.text(0, 0.3, 'behaviour now', color='#d7191c', fontsize=8, ha='center')
    a.set_xlim(-70, 35); a.set_ylim(-1, 1); a.set_yticks([]); a.set_xlabel('seconds relative to the behaviour sample (negative = the signal before it)', fontsize=8)
    a.set_title(f"the '{window}' lag window: the decoder sees the signal at these {len(lags_s)} moments", fontsize=9, loc='left')
    y = P['T'][target].to_numpy(float)
    train = fl[0][0]
    ff = si.fold_features(W, train, y, lags_s)
    d = si.designs_from(W, ff, lags_s)
    dn = si.designs_from(W, ff, lags_s, c=si.shifted_modes(ff, int(res.get('shift_example', 200)), dt, 'surrogate'))
    for i, (X, ttl) in enumerate(((d['mean'], f"features of 'mean': m0 at {len(lags_s)} lags (rows)"),
                                  (d['mean+modes3'][:, len(lags_s):], f"extra features of 'mean+modes3': c1, c2, c3 at {len(lags_s)} lags each"),
                                  (dn['mean+modes3'][:, len(lags_s):], 'the surrogate copy: the part of c_k that the level predicts is kept, the rest is time-shifted'))):
        a = fig.add_subplot(gs[2 + i])
        lim = np.nanpercentile(np.abs(X[np.isfinite(X)]), 98)
        a.imshow(X.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=[t[0], t[-1], X.shape[1], 0])
        a.set_title(ttl, fontsize=9, loc='left')
        a.set_ylabel('feature', fontsize=8)
        if i < 2:
            a.tick_params(labelbottom=False)
    fig.axes[-1].set_xlabel('time (s)')
    fig.suptitle(f"{P['name']}: how the decoder is trained and tested ({TLAB.get(target, target)}, {window} window)", fontsize=11)
    return fig


# ----------------------------------------------------------------------------- 4. example predictions
def fig_example_predictions(P: dict, res: dict, target='vel_lp', window='causal', figsize=(15, 8.5)):
    """Held-out predictions for one worm: the behaviour and the level model's prediction; the residual and the
    two-stage prediction of it from the modes; the nested mean vs mean+modes3 predictions; scatters."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    t = P['T']['t'].to_numpy()
    y = P['T'][target].to_numpy(float)
    pr = res['preds'][f'{target}|{window}']
    ts = res['two_stage'].get(target)
    tab = res['table']
    h = tab[(tab.target == target) & (tab.window == window) & (~tab.gbm)].set_index('model')
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 4, figure=fig, width_ratios=[3, 0.8, 0.8, 0.8], hspace=0.45, wspace=0.35)
    a = fig.add_subplot(gs[0, 0]); stf._shade(a, P)
    a.plot(t, y, c='k', lw=1, label='behaviour (held-out frames)')
    a.plot(t, pr['mean'], c='0.5', lw=1, label=f"level model: R² {h.loc['mean', 'r2']:.2f}")
    a.set_title(f'stage 1: predict {TLAB.get(target, target)} from the level (m0) alone', fontsize=9, loc='left'); a.legend(fontsize=7, loc='upper right'); a.set_xlim(t[0], t[-1])
    a = fig.add_subplot(gs[1, 0]); stf._shade(a, P)
    if ts is not None:
        a.plot(t, ts['resid'], c='k', lw=1, label='what the level could not predict (residual)')
        a.plot(t, ts['pred_space'], c='#1b9e77', lw=1, label=f"predicted from the modes alone: R² {ts['r2_space']:.2f} of the residual")
    a.axhline(0, c='k', lw=0.4); a.legend(fontsize=7, loc='upper right'); a.set_xlim(t[0], t[-1])
    a.set_title('stage 2 (illustration): can the modes predict the part the level missed?', fontsize=9, loc='left')
    a = fig.add_subplot(gs[2, 0]); stf._shade(a, P)
    a.plot(t, y, c='k', lw=1, label='behaviour')
    a.plot(t, pr['mean'], c='0.5', lw=1, label=f"mean: R² {h.loc['mean', 'r2']:.2f}")
    a.plot(t, pr['mean+modes3'], c='#1b9e77', lw=1, label=f"mean+modes3: R² {h.loc['mean+modes3', 'r2']:.2f}  (added {h.loc['mean+modes3', 'added_vs_mean']:+.3f}; surrogate null 95 % {h.loc['mean+modes3', 'null_surrogate95_vs_mean']:+.3f})")
    a.legend(fontsize=7, loc='upper right'); a.set_xlim(t[0], t[-1]); a.set_xlabel('time (s)')
    a.set_title('the nested comparison (the number that counts): level vs level + modes, same frames', fontsize=9, loc='left')
    for j, (m, lab) in enumerate((('mean', 'level'), ('proj', 'best fixed weighting'), ('mean+modes3', 'level + 3 modes'))):
        a = fig.add_subplot(gs[0, 1 + j])
        ok = np.isfinite(pr[m]) & np.isfinite(y)
        a.scatter(y[ok], pr[m][ok], s=4, c='k', alpha=0.4)
        a.set_title(f"{lab}\nR² {h.loc[m, 'r2']:.2f}", fontsize=8); a.set_xlabel('actual', fontsize=7); a.set_ylabel('predicted', fontsize=7)
    a = fig.add_subplot(gs[1:, 1:])
    ms = ['mean', 'proj'] + [f'mean+modes{k}' for k in si.KS] + [f'proj+modes{k}' for k in si.KS] + ['mean+bands']
    vals = [h.loc[m, 'value'] if m in h.index else np.nan for m in ms]
    a.bar(range(len(ms)), vals, color=['0.4', '0.6'] + ['#1b9e77'] * 4 + ['#7570b3'] * 4 + ['#d95f02'])
    for i, m in enumerate(ms):
        if m in h.index and 'modes' in m:
            a.scatter([i], [h.loc['mean', 'value'] + h.loc[m, 'null_surrogate95_vs_mean']], marker='_', c='k', s=80, zorder=3)
    a.set_xticks(range(len(ms))); a.set_xticklabels([MLAB.get(m, m) for m in ms], rotation=60, ha='right', fontsize=7)
    a.set_ylabel('held-out AUC' if si.is_clf(target) else 'held-out R²', fontsize=8)
    a.set_title('every model on the same frames (black tick: level + surrogate-null 95 % of the added score)', fontsize=8)
    fig.suptitle(f"{P['name']}: does the changing pattern help predict {TLAB.get(target, target)}? ({window} window)", fontsize=11)
    return fig


# ----------------------------------------------------------------------------- 5. partial-correlation maps
def fig_partial_corr(cached: dict, target='vel_lp', figsize=None, pct=98):
    """Mode × lag maps of the partial correlation between the behaviour and each mode's time course given the lagged
    level, per worm; black contour = family-wise 95 % of the shift null (a cell inside it survives the search over
    the whole map)."""
    import matplotlib.pyplot as plt
    names = [n for n in cached if target in cached[n].get('pcmap', {})]
    ncol = min(5, max(1, len(names)))
    nrow = int(np.ceil(len(names) / ncol))
    figsize = figsize or (2.8 * ncol + 1.5, 2.2 * nrow + 1)
    fig, ax = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
    im = None
    for i, n in enumerate(names):
        a = ax[i // ncol, i % ncol]
        pc = cached[n]['pcmap'][target]
        M, L = pc['M'], pc['lags_s']
        im = a.imshow(M, aspect='auto', cmap=CM, vmin=-0.4, vmax=0.4, extent=[-L[0], -L[-1], M.shape[0] + 0.5, 0.5])
        if np.isfinite(pc['fwer95']):
            a.contour(-L, np.arange(1, M.shape[0] + 1), np.abs(M), levels=[pc['fwer95']], colors='k', linewidths=0.8)
        a.axvline(0, c='k', lw=0.4, ls=':')
        a.set_yticks(range(1, M.shape[0] + 1)); a.set_yticklabels([f'mode {k}' for k in range(1, M.shape[0] + 1)], fontsize=7)
        a.set_title(n, fontsize=8, color=GC[cached[n]['table'].group.iloc[0]])
        a.tick_params(labelsize=7)
    for i in range(len(names), nrow * ncol):
        ax[i // ncol, i % ncol].axis('off')
    for a in ax[-1]:
        a.set_xlabel('seconds relative to the behaviour (negative = signal before)', fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=ax.ravel().tolist(), fraction=0.02, pad=0.01).set_label('partial r given the level', fontsize=8)
    fig.suptitle(f'where would extra information sit? partial correlation of {TLAB.get(target, target)} with each mode, given the level (contour = family-wise 95 % null)', fontsize=10)
    return fig


# ----------------------------------------------------------------------------- 6. headline
def _groups(tab):
    return {n: tab[tab.worm == n].group.iloc[0] for n in tab.worm.unique()}


def fig_headline(tab: pd.DataFrame, ps: pd.DataFrame = None, target='vel_lp', window='causal', k: int = 3, figsize=(15, 4.6)):
    """Per target: (i) per-worm held-out score for level → best fixed weighting → level + k modes → proj + k modes,
    worms joined, sensor and GFP side by side; (ii) the added score of the modes over each baseline with the
    surrogate-null 95 % (black tick) and the count of worms above it; (iii) the power curve with the detected g."""
    import matplotlib.pyplot as plt
    h = tab[(tab.target == target) & (tab.window == window) & (~tab.gbm)]
    groups = _groups(h)
    models = ['mean', 'proj', f'mean+modes{k}', f'proj+modes{k}']
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.4, 1.2, 1]))
    a = ax[0]
    for gi, g in enumerate(st.GROUPS):
        ns = [n for n in groups if groups[n] == g]
        base = gi * (len(models) + 1)
        M = []
        for n in ns:
            hh = h[h.worm == n].set_index('model')
            v = [hh.loc[m, 'value'] if m in hh.index else np.nan for m in models]
            M.append(v)
            a.plot(base + np.arange(len(models)), v, c=GC[g], lw=0.7, alpha=0.6)
            a.scatter(base + np.arange(len(models)), v, c=GC[g], s=16, zorder=3)
        if M:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                a.hlines(np.nanmean(np.array(M, float), 0), base + np.arange(len(models)) - 0.3, base + np.arange(len(models)) + 0.3, color='k', lw=2, zorder=4)
        a.text(base + 1.5, 1.01, GLAB[g], transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC[g])
    a.set_xticks([gi * (len(models) + 1) + i for gi in range(2) for i in range(len(models))])
    a.set_xticklabels([MLAB[m] for _ in range(2) for m in models], rotation=60, ha='right', fontsize=7)
    a.axhline(0.5 if si.is_clf(target) else 0, c='k', lw=0.5)
    a.set_ylabel('held-out ' + ('AUC' if si.is_clf(target) else 'R²'))
    a.set_title('each worm, four models on the same frames', fontsize=9)
    a = ax[1]
    for gi, g in enumerate(st.GROUPS):
        ns = [n for n in groups if groups[n] == g]
        for bi, base in enumerate(('mean', 'proj')):
            m = f'{base}+modes{k}'
            d = np.array([h[(h.worm == n) & (h.model == m)][f'added_vs_{base}'].iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
            n95 = np.array([h[(h.worm == n) & (h.model == m)][f'null_surrogate95_vs_{base}'].iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
            x0 = gi * 3 + bi
            a.bar(x0, np.nanmean(d) if d.size else np.nan, 0.6, color=GC[g], alpha=0.4, lw=0)
            a.scatter(np.full(d.size, x0) + np.linspace(-0.15, 0.15, d.size), d, c=GC[g], s=16, zorder=3)
            a.scatter([x0], [np.nanmean(n95)], marker='_', c='k', s=90, zorder=4)
            if d.size:
                a.text(x0, np.nanmax(d) + 0.01, f'{int(np.nansum(d > n95))}/{int(np.isfinite(d).sum())}\nabove null', ha='center', fontsize=6)
    a.set_xticks([0, 1, 3, 4]); a.set_xticklabels(['modes\nover level', 'modes over\nbest weighting'] * 2, fontsize=7)
    a.text(0.5, 1.01, GLAB['g5ht'], transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['g5ht'])
    a.text(3.5, 1.01, GLAB['gfp'], transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['gfp'])
    a.axhline(0, c='k', lw=0.5)
    a.set_ylabel(f'added {"AUC" if si.is_clf(target) else "R²"} from {k} modes (paired per worm)')
    a.set_title('what the changing pattern adds (black tick: surrogate null 95 %)', fontsize=9)
    a = ax[2]
    if ps is not None and (ps.target == target).any():
        p = ps[ps.target == target].sort_values('g')
        a.plot(p.var_frac, p.frac_above_null, 'o-', c='k', ms=4, label='3 modes: fraction of worms above the null')
        if 'frac_above_null_k1' in p:
            a.plot(p.var_frac, p.frac_above_null_k1, 's-', c='#1b9e77', ms=4, label='1 mode')
        a.plot(p.var_frac, p.frac_pos, 'o--', c='0.6', ms=4, label='3 modes: added > 0')
        a.axhline(5 / 7, c='k', lw=0.5, ls=':')
        det = p[p.detected]
        if p.iloc[0].detected:
            a.text(0.02, 0.05, 'the real data already exceed the null\nwithout injection (middle panel), so this\ncurve is not a power estimate for this target',
                   transform=a.transAxes, fontsize=7, color='#d7191c', va='bottom')
        elif len(det):
            a.axvline(det.var_frac.min(), c='#d7191c', lw=1)
            a.text(det.var_frac.min(), 0.1, f'  detected from\n  {det.var_frac.min():.0%} of variance', color='#d7191c', fontsize=7)
        a.set_xscale('log'); a.set_xlabel('injected spatial information (fraction of behaviour variance)', fontsize=8)
        a.set_ylabel('fraction of sensor worms'); a.legend(fontsize=6, loc='upper left')
        a.set_title('power: how strong a spatial relation must be to be seen', fontsize=9)
    else:
        a.axis('off')
    fig.suptitle(f'{TLAB.get(target, target)} ({window} window): does the spatiotemporal profile add information beyond the level?', fontsize=11)
    fig.tight_layout()
    return fig


def fig_k_sweep(tab: pd.DataFrame, window='causal', base='mean', figsize=(15, 3.6), targets=None):
    """Added score over ``base`` as a function of the number of modes k (and the bands), per worm, per target."""
    import matplotlib.pyplot as plt
    targets = [t for t in (targets or si.TARGETS) if (tab.target == t).any()]
    fig, ax = plt.subplots(1, len(targets), figsize=figsize, squeeze=False)
    for j, t in enumerate(targets):
        a = ax[0, j]
        h = tab[(tab.target == t) & (tab.window == window) & (~tab.gbm)]
        groups = _groups(h)
        ms = [f'{base}+modes{k}' for k in si.KS] + (['mean+bands'] if base == 'mean' else [])
        for n, g in groups.items():
            hh = h[h.worm == n].set_index('model')
            v = [hh.loc[m, f'added_vs_{base}'] if m in hh.index else np.nan for m in ms]
            a.plot(range(len(ms)), v, 'o-', c=GC[g], ms=3, lw=0.8, alpha=0.7)
            n95 = [hh.loc[m, f'null_surrogate95_vs_{base}'] if m in hh.index else np.nan for m in ms]
            a.plot(range(len(ms)), n95, c=NULL_C, lw=0.6, ls=':')
        a.axhline(0, c='k', lw=0.5)
        a.set_xticks(range(len(ms))); a.set_xticklabels([f'k={k}' for k in si.KS] + (['bands'] if base == 'mean' else []), fontsize=8)
        a.set_title(TLAB.get(t, t), fontsize=9); a.set_ylabel(f'added vs {base}', fontsize=8)
    fig.suptitle(f'how the added score depends on the number of modes ({window} window; dotted grey = each worm\'s surrogate null 95 %)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_compare(tab: pd.DataFrame, what: str = 'window', k: int = 3, figsize=(15, 3.6), targets=None):
    """Paired comparison of the added score (mean+modes_k − mean) between the causal and full windows
    (``what='window'``) or between ridge and gradient boosting (``what='gbm'``), per worm and target."""
    import matplotlib.pyplot as plt
    targets = [t for t in (targets or si.TARGETS) if (tab.target == t).any()]
    fig, ax = plt.subplots(1, len(targets), figsize=figsize, squeeze=False)
    m = f'mean+modes{k}'
    for j, t in enumerate(targets):
        a = ax[0, j]
        if what == 'window':
            A = tab[(tab.target == t) & (tab.model == m) & (~tab.gbm) & (tab.window == 'causal')].set_index('worm').added_vs_mean
            B = tab[(tab.target == t) & (tab.model == m) & (~tab.gbm) & (tab.window == 'full')].set_index('worm').added_vs_mean
            labs = ['causal\n(signal before)', 'full\n(before and after)']
        else:
            A = tab[(tab.target == t) & (tab.model == m) & (~tab.gbm) & (tab.window == 'causal')].set_index('worm').added_vs_mean
            B = tab[(tab.target == t) & (tab.model == m) & (tab.gbm) & (tab.window == 'causal')].set_index('worm').added_vs_mean
            labs = ['ridge\n(linear)', 'gradient boosting\n(nonlinear)']
        groups = _groups(tab[tab.target == t])
        for n in A.index.intersection(B.index):
            g = groups[n]
            a.plot([0, 1], [A[n], B[n]], c=GC[g], lw=0.8, alpha=0.7); a.scatter([0, 1], [A[n], B[n]], c=GC[g], s=16, zorder=3)
        a.axhline(0, c='k', lw=0.5); a.set_xticks([0, 1]); a.set_xticklabels(labs, fontsize=8); a.set_xlim(-0.5, 1.5)
        a.set_title(TLAB.get(t, t), fontsize=9); a.set_ylabel(f'added vs level ({k} modes)', fontsize=8)
    fig.suptitle('the added score of the modes under ' + ('the two lag windows' if what == 'window' else 'a linear and a nonlinear read-out'), fontsize=10)
    fig.tight_layout()
    return fig


def fig_synthetic_controls(syn: dict, figsize=(12, 3.8)):
    """The nested comparison on data with known truth: the three toy kymographs and the front-gated synthetic worm."""
    import matplotlib.pyplot as plt
    names = list(syn)
    fig, ax = plt.subplots(1, len(names), figsize=figsize, squeeze=False)
    for j, n in enumerate(names):
        tab = syn[n]
        h = tab[(tab.window == 'causal') & (~tab.gbm)]
        targets = list(h.target.unique())
        a = ax[0, j]
        for i, t in enumerate(targets):
            hh = h[h.target == t].set_index('model')
            v = [hh.loc[m, 'value'] for m in ('mean', 'proj', 'mean+modes3')]
            a.plot(np.arange(3) + i * 0.08, v, 'o-', ms=4, label=TLAB.get(t, t))
            a.scatter([2 + i * 0.08], [hh.loc['mean', 'value'] + hh.loc['mean+modes3', 'null_surrogate95_vs_mean']], marker='_', c='k', s=80, zorder=3)
        a.set_xticks(range(3)); a.set_xticklabels(['level', 'best fixed\nweighting', 'level +\n3 modes'], fontsize=8)
        a.set_title(n, fontsize=9); a.axhline(0, c='k', lw=0.5)
        if j == 0:
            a.set_ylabel('held-out R² / AUC'); a.legend(fontsize=7)
    fig.suptitle('known truth: the test finds information only where the changing pattern carries it (black tick: level + surrogate null 95 %)', fontsize=10)
    fig.tight_layout()
    return fig
