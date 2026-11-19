"""Figures of notebook 21 (flow with a gain / loss term). ``S`` is the dict of ``source.analyze``; axes, colours and
conventions are those of ``figures`` (A-P in µm from the nose on every spatial axis)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import project as P
from . import release as RL
from . import source as SO
from .config import Config
from .figures import (CM, EVENT_LABELS, _ap, _event_lines, _image, _kymo, _nanmean, _quiver, _save, _ulim, apply_style)

MODEL_LABELS = {'bc': 'plain (brightness constancy)', 'mult': 'with a rate term  m·(S − b)', 'add': 'with a uniform source  c',
                'both': 'rate + source'}
PART_COLORS = {'uniq_rate': '#5e3c99', 'shared': '0.7', 'uniq_flow': '#e08214'}


def fig_validation(runs: dict, cfg: Config, model: str = 'mult', t_lim=(20, 170)):
    """Synthetic ground truth, one row per movie: the signal, u_x from the plain estimator, u_x with the rate term,
    and the fitted rate m. With no transport the third column should be empty; with real motion it should stay."""
    apply_style(cfg)
    titles = {'translate': 'translation (real motion)', 'stationary_bump': 'rise / decay in place', 'baseline_shift': 'in place, on a standing profile',
              'hetero_decay': 'in place, decay rate varies along A-P', 'true_contraction': 'advection into a sink (real motion)'}
    n = len(runs)
    fig, ax = plt.subplots(n, 4, figsize=(cfg.style.width, 1.9 * n + 0.6), sharex=True, sharey=True, squeeze=False)
    for i, (kind, (B, G, EV)) in enumerate(runs.items()):
        Kb, Km = SO.kymos(B, G['bc'], cfg), SO.kymos(B, G[model], cfg)
        lim = _ulim(Kb['ux'], cfg)
        _kymo(ax[i, 0], Kb['S'], Kb['t'], Kb['x'], CM['signal'], cbar=False)
        _kymo(ax[i, 1], Kb['ux'], Kb['t'], Kb['x'], CM['fluc'], -lim, lim, cbar=False)
        _kymo(ax[i, 2], Km['ux'], Km['t'], Km['x'], CM['fluc'], -lim, lim, 'u_x (µm/s)')
        ml = np.nanpercentile(np.abs(Km['m']), 98) if np.isfinite(Km['m']).any() else 0.1
        _kymo(ax[i, 3], Km['m'], Km['t'], Km['x'], CM['div'], -ml, ml, 'm (1/s)')
        ax[i, 0].set_ylabel(f'{titles.get(kind, kind)}\nA-P (µm)', fontsize=cfg.style.font - 1)
        for a in ax[i, 1:]:
            a.set_ylabel('')
    for a, t in zip(ax[0], ('signal', 'u_x, plain estimator', f'u_x, {MODEL_LABELS[model]}', 'fitted rate m (+ gain, − loss)')):
        a.set_title(t, fontsize=cfg.style.font)
    for a in ax[-1]:
        a.set_xlabel('time (s)')
    ax[0, 0].set_xlim(*t_lim)
    fig.tight_layout()
    return _save(fig, 'source_validation', cfg)


def fig_kymos(B: dict, A: dict, S: dict, cfg: Config, model: str = 'mult', t_lim=None, simple: bool = False):
    """A-P × time: the signal; u_x from the plain estimator; u_x with the rate term (same colour scale); the rate m;
    the decay rate λ = −m − ∇·u; and how well motion and rate can be told apart (ident)."""
    apply_style(cfg)
    Kb, Km = S['K']['bc'], S['K'][model]
    t, x = Kb['t'], Kb['x']
    rows = [('S', Kb['S'], CM['signal'], (B['s_lo'], B['s_hi']), 'ΔR/R₀'),
            ('u_x, plain', Kb['ux'], CM['fluc'], None, 'u_x (µm/s)'),
            (f'u_x, {MODEL_LABELS[model]}', Km['ux'], CM['fluc'], None, 'u_x (µm/s)')]
    if 'm' in Km:
        rows += [('rate m (+ gain, − loss)', Km['m'], CM['div'], 'sym', 'm (1/s)'),
                 ('decay rate λ = −m − ∇·u', Km['lam'], CM['div'], 'sym', 'λ (1/s)')]
    else:
        rows += [('source c', Km['c'], CM['div'], 'sym', 'c (ΔR/R₀ / s)')]
    rows += [('identifiability (0 = motion and rate indistinguishable)', Km['ident'], 'viridis', (0, 0.5), 'ident')]
    if simple:                                             # signal, flow before, flow after, rate
        rows = [r for r in rows[:4]]
        rows[1] = ('apparent flow u_x: plain estimator', *rows[1][1:])
        rows[2] = ('flow u_x once a rate of change in place is allowed', *rows[2][1:])
        rows[3] = ('the rate the fit found: red = gaining signal, blue = losing signal (fraction per second)', *rows[3][1:])
    fig, ax = plt.subplots(len(rows), 1, figsize=(cfg.style.width, len(rows) * cfg.style.row_h * 0.85), sharex=True)
    lim = _ulim(Kb['ux'], cfg)
    for a, (title, M, cmap, rng, lab) in zip(ax, rows):
        if rng is None:
            vmin, vmax = -lim, lim
        elif rng == 'sym':
            v = np.nanpercentile(np.abs(M), 98) if np.isfinite(M).any() else 1
            vmin, vmax = -v, v
        else:
            vmin, vmax = rng
        _kymo(a, M, t, x, cmap, vmin, vmax, lab)
        a.set_title(title, loc='left', fontsize=cfg.style.font)
        _event_lines(a, A['EV'], cfg)
    ax[-1].set_xlabel('time from the food encounter (s)')
    if t_lim:
        ax[0].set_xlim(*t_lim)
    fig.tight_layout()
    return _save(fig, f'source_kymos_{model}', cfg, B)


def fig_eta(B: dict, A: dict, S: dict, cfg: Config, model: str = 'mult', n_shift: int | None = None):
    """Rise starts (top) and peaks (bottom): event-triggered u_x from the plain estimator, u_x with the rate term,
    the rate m, and what flow explains beyond the rate (unique share of the windowed S_t²). Contours: outside the
    95 % band of circularly shifted event times."""
    apply_style(cfg)
    Kb, Km = S['K']['bc'], S['K'][model]
    ec = cfg.eta
    ns = ec.n_shift if n_shift is None else n_shift
    rate_key = 'm' if 'm' in Km else 'c'
    cols = (('u_x, plain (µm/s)', Kb['ux'], CM['fluc']), ('u_x, with the rate term (µm/s)', Km['ux'], CM['fluc']),
            (f'rate {rate_key}', Km[rate_key], CM['div']), ('flow beyond the rate (unique R²)', Km['uniq_flow'], 'magma'))
    fig, ax = plt.subplots(2, 4, figsize=(cfg.style.width, 6.2), squeeze=False)
    valid = (B['t'] >= 0) if B.get('enc') is not None else None
    for i, kind in enumerate(('rise', 'fall')):
        ons = A['frames'].get(kind, np.array([], int))
        lim_u = None
        for j, (lab, M, cmap) in enumerate(cols):
            a = ax[i, j]
            if not len(ons):
                continue
            r = P.eta(M, ons, B['dt'], ec.win_s, None, ns if len(ons) > 1 else 0, ec.min_shift_s, valid)
            if j == 0:
                lim_u = np.nanpercentile(np.abs(r['mean']), 99) if np.isfinite(r['mean']).any() else 1
            if j < 2:
                vmin, vmax = -lim_u, lim_u
            elif j == 2:
                v = np.nanpercentile(np.abs(r['mean']), 99) if np.isfinite(r['mean']).any() else 1
                vmin, vmax = -v, v
            else:
                vmin, vmax = 0, max(np.nanpercentile(r['mean'], 99), 1e-3) if np.isfinite(r['mean']).any() else 1
            im = a.imshow(r['mean'].T, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, extent=[r['t'][0], r['t'][-1], Kb['x'][-1], Kb['x'][0]])
            plt.colorbar(im, ax=a, fraction=0.04, pad=0.02)
            if r['null_lo'] is not None and j < 3:
                sig = ((r['mean'] > r['null_hi']) | (r['mean'] < r['null_lo'])).astype(float)
                a.contour(r['t'], Kb['x'], sig.T, levels=[0.5], colors='k', linewidths=0.5)
            a.axvline(0, color='k', lw=0.6, ls='--')
            _ap(a, Kb['x'], 'y', label=(j == 0))
            a.set_title(lab if i == 0 else '', fontsize=cfg.style.font)
            a.set_xlabel(f'time from {EVENT_LABELS[kind]} (s)')
        ax[i, 0].set_ylabel(f'{kind}s (n = {len(ons)})\nA-P (µm)')
    fig.tight_layout()
    return _save(fig, f'source_eta_{model}', cfg, B)


def fig_partition(S: dict, cfg: Config, B=None):
    """Of the change of the signal in each window (S_t²): the share only the rate term explains (purple), the share
    either motion or rate could explain (grey), the share only flow explains (orange). Median over voxels with an
    estimate, for all frames, rises and falls, per model."""
    apply_style(cfg)
    part = S['part']
    models = list(part['model'].unique())
    fig, ax = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), sharey=True, squeeze=False)
    for a, mdl in zip(ax[0], models):
        d = part[part.model == mdl]
        bottom = np.zeros(len(d))
        for key, lab in (('uniq_rate', 'rate only'), ('shared', 'either'), ('uniq_flow', 'flow only')):
            v = np.clip(d[key].to_numpy(float), 0, None)
            a.bar(range(len(d)), v, bottom=bottom, color=PART_COLORS[key], label=lab)
            bottom += v
        a.set_xticks(range(len(d)))
        a.set_xticklabels(d['frames'])
        a.set_title(MODEL_LABELS.get(mdl, mdl), fontsize=cfg.style.font)
    ax[0, 0].set_ylabel('share of windowed S_t² explained')
    ax[0, -1].legend()
    fig.tight_layout()
    return _save(fig, 'source_partition', cfg, B)


def fig_event_flow(B: dict, A: dict, S: dict, cfg: Config, model: str = 'mult'):
    """What is left of the release / contraction pattern. (A) mean u_x(x) during rises and (B) over the sink window of
    falls: plain estimator (thin grey, one line per event; thick = mean) against the fit with the rate term (colour).
    (C) the velocity jump across the source and the sink, and (D) the net u_x, per model."""
    apply_style(cfg)
    Kb, Km, x = S['K']['bc'], S['K'][model], S['K']['bc']['x']
    fig, ax = plt.subplots(1, 4, figsize=(cfg.style.width, 3.5), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1, 1]))
    for a, (T, f1c, col, lab) in zip(ax, ((A['R'], 'f1', cfg.style.rise_color, 'rises'), (A['F'], 'fw', cfg.style.fall_color, 'falls (sink window)'))):
        pb, pm = [], []
        for e in T.itertuples():
            sl = slice(int(e.f0), int(getattr(e, f1c)) + 1)
            pb.append(RL.smooth_profile(_nanmean(Kb['ux'][sl], 0), cfg.release.smooth_um))
            pm.append(RL.smooth_profile(_nanmean(Km['ux'][sl], 0), cfg.release.smooth_um))
            a.plot(x, pb[-1], color='0.75', lw=0.6)
            a.plot(x, pm[-1], color=col, lw=0.6, alpha=0.5)
        if pb:
            a.plot(x, _nanmean(np.asarray(pb), 0), color='0.3', lw=2.2, label='plain')
            a.plot(x, _nanmean(np.asarray(pm), 0), color=col, lw=2.2, label='with the rate term')
        a.axhline(0, color='0.5', lw=0.6)
        _ap(a, x, 'x')
        a.set_ylabel('mean u_x (µm/s)')
        a.set_title(lab, loc='left', fontsize=cfg.style.font)
        a.legend(fontsize=cfg.style.font - 2)
    EF = S['EF']
    models = list(EF['model'].unique())
    for a, key, lab in ((ax[2], 'jump', 'u_x behind − in front (µm/s)'), (ax[3], 'net_ux', 'net u_x (µm/s, + = to the tail)')):
        for k, (kind, col) in enumerate((('rise', cfg.style.rise_color), ('fall', cfg.style.fall_color))):
            d = EF[EF.kind == kind].set_index('model').reindex(models)
            a.bar(np.arange(len(models)) + (k - 0.5) * 0.4, d[key], 0.38, color=col, label=f'{kind}s')
        a.axhline(0, color='0.5', lw=0.6)
        a.set_xticks(range(len(models)))
        a.set_xticklabels(['plain' if m == 'bc' else m for m in models])
        a.set_ylabel(lab)
    ax[2].set_title('across the source (+) / sink (−)', loc='left', fontsize=cfg.style.font)
    ax[3].set_title('net direction', loc='left', fontsize=cfg.style.font)
    ax[3].legend(fontsize=cfg.style.font - 2)
    fig.tight_layout()
    return _save(fig, f'source_event_flow_{model}', cfg, B)


def fig_mean_fields(B: dict, A: dict, S: dict, cfg: Config, model: str = 'mult'):
    """Mean 2-D field of all rises (top) and of the sink window of all falls (bottom), on the mean signal change:
    plain estimator (left) against the fit with the rate term (right), same arrow scale; and the mean rate map."""
    apply_style(cfg)
    G = S['G']
    fig, ax = plt.subplots(2, 3, figsize=(cfg.style.width, 2 * cfg.style.width / 3 * 66 / 166 * 1.55), squeeze=False)
    for i, (T, f1c, lab) in enumerate(((A['R'], 'f1', 'rises'), (A['F'], 'fw', 'falls'))):
        if not len(T):
            continue
        fr = np.concatenate([np.arange(int(e.f0), int(getattr(e, f1c)) + 1) for e in T.itertuples()])
        d = _nanmean(np.stack([_nanmean(B['X'][max(0, int(getattr(e, f1c)) - 2):int(getattr(e, f1c)) + 3], 0)
                               - _nanmean(B['X'][max(0, int(e.f0) - 2):int(e.f0) + 3], 0) for e in T.itertuples()]), 0)
        lim = np.nanpercentile(np.abs(d), 99.5)
        ub = (_nanmean(G['bc']['u_x'][fr], 0), _nanmean(G['bc']['u_y'][fr], 0))
        um = (_nanmean(G[model]['u_x'][fr], 0), _nanmean(G[model]['u_y'][fr], 0))
        sp = np.hypot(*ub)
        scale = max(np.nanpercentile(sp, 95), 1e-6) / 8 if np.isfinite(sp).any() else 1.0
        for j, (u, name) in enumerate(((ub, 'plain estimator'), (um, 'with the rate term'))):
            _image(ax[i, j], d, B, cmap=CM['fluc'], vmin=-lim, vmax=lim, ylabel=(j == 0))
            _quiver(ax[i, j], B, u[0], u[1], scale=scale, color='k', width=0.005)
            ax[i, j].set_title(f'{lab}: {name}', fontsize=cfg.style.font)
        key = 'm' if 'm' in G[model] else 'c'
        mm = _nanmean(G[model][key][fr], 0)
        v = np.nanpercentile(np.abs(mm), 98) if np.isfinite(mm).any() else 1
        im = _image(ax[i, 2], mm, B, cmap=CM['div'], vmin=-v, vmax=v, ylabel=False)
        plt.colorbar(im, ax=ax[i, 2], fraction=0.03).set_label(f'{key} (1/s)' if key == 'm' else key)
        ax[i, 2].set_title(f'{lab}: mean rate (+ gain, − loss)', fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, f'source_mean_fields_{model}', cfg, B)


def fig_rate_profile(B: dict, A: dict, S: dict, cfg: Config):
    """Decay rate along A-P during falls, three ways: the log-slope λ(x) of notebook 20 (black; each position on its
    own, no flow), −m from the joint fit (purple), and λ = −m − ∇·u (orange; the loss rate if u is real transport)."""
    apply_style(cfg)
    RP = S['RP']
    fig, ax = plt.subplots(figsize=(cfg.style.width * 0.5, 3.4))
    for row in RP['neg_m']:
        ax.plot(RP['x'], row, color=cfg.style.fall_color, lw=0.5, alpha=0.35)
    with np.errstate(all='ignore'):
        ax.plot(RP['x'], np.nanmedian(RP['neg_m'], 0), color=cfg.style.fall_color, lw=2.2, label='−m (joint fit)')
        ax.plot(RP['x'], np.nanmedian(RP['lam'], 0), color=cfg.style.rise_color, lw=2.2, label='−m − ∇·u')
    ax.plot(A['FRc']['x'], A['het']['profile'], color='k', lw=2.2, label='log-slope λ(x) (notebook 20)')
    ax.axhline(0, color='0.5', lw=0.6)
    _ap(ax, S['K']['bc']['x'], 'x')
    ax.set_ylabel('decay rate during falls (1/s)')
    ax.legend(fontsize=cfg.style.font - 2)
    fig.tight_layout()
    return _save(fig, 'source_rate_profile', cfg, B)


def fig_alias(B: dict, A: dict, S: dict, cfg: Config, cycle: int | None = None, pad_s: float = 8.0):
    """One cycle: u_x with the rate term on the data (left) and on the two no-transport movies, same colour scale.
    What the no-transport movies still show is the leak of in-place change into flow that the rate term does not
    remove; what the data show beyond that is the candidate for real movement."""
    apply_style(cfg)
    Km, KA, cyc = S['K']['mult'], S['KA'], A['cyc']
    names = list(KA)
    fig, ax = plt.subplots(1, len(names) + 2, figsize=(cfg.style.width, 3.2), sharex=True, sharey=True, squeeze=False)
    if not len(cyc):
        return fig
    c = cyc.sort_values('rise_amp').iloc[-1] if cycle is None else cyc.iloc[cycle]
    pad = int(round(pad_s / B['dt']))
    nw = int(round(2 * cfg.release.sink_win_s / B['dt']))
    f0, f1 = max(0, int(c.f0) - pad), min(B['T'] - 1, min(int(c.f1), int(c.fp) + nw) + pad)
    tt = Km['t'][f0:f1 + 1] - c.tp
    ext = [tt[0], tt[-1], Km['x'][-1], Km['x'][0]]
    lim = _ulim(S['K']['bc']['ux'][f0:f1 + 1], cfg)
    panels = [('plain estimator, data', S['K']['bc']['ux']), ('rate term, data', Km['ux'])] + [(f'rate term, {n} model\n(no transport)', KA[n]['ux']) for n in names]
    for a, (lab, M) in zip(ax[0], panels):
        im = a.imshow(M[f0:f1 + 1].T, aspect='auto', cmap=CM['fluc'], vmin=-lim, vmax=lim, extent=ext)
        a.axvline(0, color='k', lw=0.6, ls='--')
        a.set_title(lab, fontsize=cfg.style.font)
        a.set_xlabel('time from the signal peak (s)')
        _ap(a, Km['x'], 'y', label=False)
    ax[0, 0].set_ylabel('A-P (µm)')
    plt.colorbar(im, ax=ax[0, -1], fraction=0.05, pad=0.03).set_label('u_x (µm/s)')
    fig.suptitle(f"{B['name']}: cycle {c.rise} → {c.fall}", y=1.12)
    return _save(fig, 'source_alias', cfg, B)


# ----------------------------------------------------------------------------- plain-language figures
def fig_intuition(cfg: Config):
    """How a fit can tell "fading in place" from "sliding sideways", on a one-dimensional bump.

    Top: the signal before (solid) and a moment later (dashed). Bottom: the change between the two (black), with the
    two shapes the fit is allowed to use: the signal itself (purple: what a rate produces) and its slope (orange:
    what movement produces). Left: fading. Middle: sliding. Right: on a one-sided flank the two give the same curve,
    so there the fit cannot decide."""
    apply_style(cfg)
    x = np.linspace(-40, 40, 401)
    g = np.exp(-0.5 * (x / 12.0) ** 2)
    L = 15.0
    flank = np.exp(-(x + 40) / L)
    cases = (('fades in place (−25 %)', g, 0.75 * g, 'a bump'),
             ('slides 4 µm towards the tail', g, np.exp(-0.5 * ((x - 4.0) / 12.0) ** 2), 'a bump'),
             ('one-sided flank: fading −25 % and\nsliding 4.3 µm are the same curve', flank, 0.75 * flank, 'a flank'))
    fig, ax = plt.subplots(2, 3, figsize=(cfg.style.width, 5.4), sharex=True)
    for j, (title, s0, s1, _) in enumerate(cases):
        ax[0, j].plot(x, s0, color='k', lw=1.8, label='before')
        ax[0, j].plot(x, s1, color='k', lw=1.8, ls='--', label='a moment later')
        if j == 2:
            ax[0, j].plot(x, np.exp(-(x + L * np.log(1 / 0.75) + 40) / L), color=cfg.style.rise_color, lw=4.5, alpha=0.45, zorder=0,
                          label='slid 4.3 µm instead')
            ax[0, j].legend(fontsize=cfg.style.font - 2)
        ax[0, j].set_title(title, fontsize=cfg.style.font)
        d = s1 - s0
        slope = np.gradient(s0, x)
        a_rate = np.sum(d * s0) / np.sum(s0 * s0)
        a_flow = np.sum(d * slope) / np.sum(slope * slope)
        ax[1, j].plot(x, d, color='k', lw=2.4, label='change')
        ax[1, j].plot(x, a_rate * s0, color=cfg.style.fall_color, lw=1.4, label='best "rate" shape (∝ signal)')
        ax[1, j].plot(x, a_flow * slope, color=cfg.style.rise_color, lw=1.4, label='best "movement" shape (∝ slope)')
        ax[1, j].axhline(0, color='0.6', lw=0.6)
        ax[1, j].set_xlabel('position (µm)')
    ax[0, 0].set_ylabel('signal')
    ax[1, 0].set_ylabel('change of the signal')
    ax[0, 0].legend(fontsize=cfg.style.font - 2)
    ax[1, 0].legend(fontsize=cfg.style.font - 2, loc='lower left')
    fig.tight_layout()
    return _save(fig, 'source_intuition', cfg)


def fig_scorecard(V, cfg: Config):
    """The test with known answers, as two bar charts. Left: movies in which nothing moves; the bar is how much flow
    the method reports anyway (0 is perfect). Right: movies in which the signal really moves; the bar is the error of
    the reported velocity, and the dashed line is the size of the true velocity."""
    apply_style(cfg)
    names = {'stationary_bump': 'bump\nin place', 'baseline_shift': 'bump on a\nstanding profile', 'hetero_decay': 'decay rate\nvaries along A-P',
             'translate': 'bump sliding\nat 1 µm/s', 'true_contraction': 'signal pulled\ninto a sink'}
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width * 0.8, 3.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    still = [(m, p) for m in ('stationary_bump', 'baseline_shift', 'hetero_decay') for p in ('rise', 'fall') if m in set(V['movie'])]
    T = V.set_index(['movie', 'model', 'phase'])
    for i, (m, p) in enumerate(still):
        for k, (mdl, col) in enumerate((('bc', '0.6'), ('mult', '#5e3c99'))):
            ax[0].bar(i + (k - 0.5) * 0.38, T.loc[(m, mdl, p), 'rms_ux'], 0.36, color=col,
                      label=('plain estimator', 'with the rate term')[k] if i == 0 else None)
        pct = 100 * T.loc[(m, 'mult', p), 'rms_ux'] / T.loc[(m, 'bc', p), 'rms_ux']
        ax[0].text(i + 0.19, T.loc[(m, 'mult', p), 'rms_ux'], f'{pct:.0f} %', ha='center', va='bottom', fontsize=cfg.style.font - 2)
    ax[0].set_xticks(range(len(still)))
    ax[0].set_xticklabels([f'{names[m]}\n({p})' for m, p in still], fontsize=cfg.style.font - 2)
    ax[0].set_ylabel('flow reported (µm/s); true value is 0')
    ax[0].set_title('nothing moves: false flow (% = what is left with the rate term)', loc='left', fontsize=cfg.style.font)
    ax[0].legend()
    moving = [(m, p) for m, p in (('translate', 'all'), ('true_contraction', 'fall')) if m in set(V['movie'])]
    for i, (m, p) in enumerate(moving):
        for k, (mdl, col) in enumerate((('bc', '0.6'), ('mult', '#5e3c99'))):
            ax[1].bar(i + (k - 0.5) * 0.38, T.loc[(m, mdl, p), 'err_ux'], 0.36, color=col)
        ax[1].plot([i - 0.42, i + 0.42], [T.loc[(m, 'bc', p), 'true_rms_ux']] * 2, color='k', ls='--', lw=1)
    ax[1].set_xticks(range(len(moving)))
    ax[1].set_xticklabels([names[m] for m, _ in moving], fontsize=cfg.style.font - 2)
    ax[1].set_ylabel('error of the velocity (µm/s)')
    ax[1].set_title('something moves: error (dashed = true speed)', loc='left', fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'source_scorecard', cfg)
