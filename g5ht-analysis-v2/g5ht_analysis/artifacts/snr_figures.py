"""Tables and figures of notebook 14 (the preprocess snr_map). Inputs: ``snr.load_all()`` (cache/snr/<worm>.npz).

Every function takes ``W`` = {name: snr.load(name)} and returns a DataFrame or a Figure. Colours: sensor green /
GFP purple (common.style); sequential maps magma; diverging RdBu_r centred on 0.
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..common.style import GROUP_COLORS, GLAB
from . import snr as S

QUANTILES = (0.0, 0.5, 0.75, 0.9)


def _q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else np.nan


def _v(Wi, key):
    """Values of ``key`` over valid voxels with a finite stored snr."""
    return Wi[key][Wi['valid'] & np.isfinite(Wi['snr_stored'])]


def candidates(Wi):
    """Artifact-clean tissue voxels: excluded for nothing, or for low snr only (their snr is stored, data is not)."""
    er = Wi['exclude_reason'].astype(np.int64)
    from g5ht_processing.preproc.params import EXCL
    return ((er & ~np.int64(EXCL['low_snr'])) == 0) & np.isfinite(Wi['snr_all'])


# ----------------------------------------------------------------------------- 1. what it is (synthetic)
def simulate(fps=1.876, T=1200, cutoff=0.3, order=4, n=300, seed=0):
    """snr of white noise (sigma = 1) plus a component of known variance S, for five shapes (four slow, one fast).
    Returns (DataFrame, (f_low, f_high)), the filter's white-noise variance fractions (``snr.filter_fractions``)."""
    from g5ht_processing.preproc.temporal import lowpass

    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps
    shapes = {
        'sine 0.02 Hz': lambda: np.sin(2 * np.pi * 0.02 * t + rng.uniform(0, 2 * np.pi)),
        'step (encounter-like)': lambda: (t > rng.uniform(0.2, 0.8) * t[-1]).astype(float),
        'linear drift (bleach-like)': lambda: t / t[-1],
        'slow random (τ = 10 s)': lambda: _ar1(T, 10 * fps, rng),
        'fast random (τ = 0.5 s)': lambda: _ar1(T, 0.5 * fps, rng),
    }
    noise = rng.standard_normal((T, n))
    f = S.filter_fractions(fps, cutoff, order)                         # (f_low, f_high)
    rows = []
    for name, gen in shapes.items():
        for Sv in (0, 0.03, 0.1, 0.3, 1, 3):
            sig = np.column_stack([gen() for _ in range(n)])
            sig = (sig - sig.mean(0)) / (sig.std(0) + 1e-12) * np.sqrt(Sv)
            x = (sig + noise).astype(np.float32)
            lp = lowpass(x, fps, cutoff, order)
            rows.append(dict(shape=name, S=Sv, snr=float(np.median(np.var(lp, 0) / np.var(x - lp, 0)))))
    return pd.DataFrame(rows), f


def _ar1(T, tau_samples, rng):
    a = np.exp(-1 / tau_samples)
    e = rng.standard_normal(T)
    x = np.empty(T)
    x[0] = e[0]
    for i in range(1, T):
        x[i] = a * x[i - 1] + np.sqrt(1 - a * a) * e[i]
    return x


def fig_simulation(df, f, fps=1.876, cutoff=0.3, order=4):
    from scipy.signal import butter, sosfreqz

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    sos = butter(order, cutoff / (fps / 2), output='sos')
    w, h = sosfreqz(sos, worN=2048, fs=fps)
    g = np.abs(h) ** 4                                     # zero-phase (filtfilt) power gain
    a = ax[0]
    a.plot(w, g, color='k', lw=2, label='low-passed part (numerator)')
    a.plot(w, (1 - np.abs(h) ** 2) ** 2, color='0.55', lw=2, label='residual part (denominator)')
    a.axvline(cutoff, color='0.7', lw=0.8, ls='--')
    a.set_xlabel('frequency (Hz)'); a.set_ylabel('power gain'); a.set_xlim(0, fps / 2)
    fl, fh = f
    a.set_title(f'(a) the split: 0.3 Hz zero-phase Butterworth at {fps:.2f} vol/s\n'
                f'white noise: {100 * fl:.0f} % / {100 * fh:.0f} % of its variance → snr = {fl / fh:.2f}', fontsize=9)
    a.legend(fontsize=8, frameon=False)
    a = ax[1]
    cols = plt.cm.cividis(np.linspace(0, 0.85, df['shape'].nunique()))
    for c, (name, d) in zip(cols, df.groupby('shape', sort=False)):
        a.plot(d['S'] + 1e-2, d['snr'], 'o-', color=c, ms=5, lw=1.5, label=name)
    s = np.logspace(-2, 0.6, 50)
    a.plot(s, (s + fl) / fh, color='k', lw=1, ls='--', label='theory: (S + f_low) / f_high')
    a.axhline(fl / fh, color='0.6', lw=0.8, ls=':')
    a.axhline(0.6, color='crimson', lw=0.8, ls=':')
    a.text(0.011, 0.62, 'preprocess cut 0.6', color='crimson', fontsize=7)
    a.set_xscale('log'); a.set_yscale('log')
    a.set_xlabel('added variance S / white-noise variance (0 drawn at 0.01)')
    a.set_ylabel('snr_map')
    a.set_title('(b) snr depends only on how much variance is SLOW,\nnot on what made it', fontsize=9)
    a.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 2. per-worm summary
def summary(W) -> pd.DataFrame:
    rows = []
    for n, Wi in W.items():
        v = Wi['valid'] & np.isfinite(Wi['snr_stored'])
        c = candidates(Wi)
        with np.errstate(all='ignore'):
            la, lb = np.log(Wi['snr_A'][v]), np.log(Wi['snr_B'][v])
        m = np.isfinite(la) & np.isfinite(lb)
        rs, rr = Wi['snr_stored'][v], Wi['snr_recomp'][v]
        mm = np.isfinite(rs) & np.isfinite(rr)
        rows.append(dict(
            worm=n, group=Wi['group'], n_valid=int(v.sum()), n_candidate=int(c.sum()),
            null_snr=Wi['f_null'], median_snr=_q(_v(Wi, 'snr_stored'), 50), p90_snr=_q(_v(Wi, 'snr_stored'), 90),
            median_snr_candidates=_q(Wi['snr_all'][c], 50), frac_low_snr=float(1 - v.sum() / max(c.sum(), 1)),
            median_excess=_q(_v(Wi, 'excess_snr'), 50),
            sd_slow=_q(_v(Wi, 'sd_slow'), 50), sd_fast=_q(_v(Wi, 'sd_fast'), 50),
            recomp_ratio=float(np.median(rr[mm] / rs[mm])) if mm.any() else np.nan,
            split_half_r=float(np.corrcoef(la[m], lb[m])[0, 1]) if m.sum() > 10 else np.nan,
            snr_pre=_q(_v(Wi, 'snr_pre'), 50), snr_post=_q(_v(Wi, 'snr_post'), 50),
            frac_vslow=_q(_v(Wi, 'frac_vslow'), 50),
            **{f'r2_{k}': _q(_v(Wi, f'r2_{k}'), 50) for k in S.REG_SETS}))
    return pd.DataFrame(rows).set_index('worm')


# ----------------------------------------------------------------------------- 3. maps
def _zmean(Wi, key, mask=None):
    m = Wi['valid'] if mask is None else mask
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(np.where(m, Wi[key], np.nan), axis=0)


def fig_maps(W, key='snr_stored', shared=True, log=True, vmin=None, vmax=None, cmap='magma', title=None):
    """z-mean maps (the QC report's projection) for every worm; ``shared`` = one colour scale for all."""
    names = list(W)
    fig, ax = plt.subplots(len(names), 1, figsize=(9, 0.95 * len(names) + 0.6), layout='constrained')
    ims = {n: _zmean(W[n], key) for n in names}
    if log:
        ims = {n: np.log10(np.where(im > 0, im, np.nan)) for n, im in ims.items()}
    allv = np.concatenate([im[np.isfinite(im)] for im in ims.values()])
    lo = vmin if vmin is not None else np.percentile(allv, 2)
    hi = vmax if vmax is not None else np.percentile(allv, 98)
    for a, n in zip(ax, names):
        im = ims[n]
        l_, h_ = (lo, hi) if shared else np.nanpercentile(im, [2, 98])
        h = a.imshow(im, cmap=cmap, vmin=l_, vmax=h_, interpolation='nearest', aspect='auto')
        a.set_xticks([]); a.set_yticks([])
        a.set_ylabel(n, rotation=0, ha='right', va='center', fontsize=8, color=GROUP_COLORS[W[n]['group']])
        if not shared:
            fig.colorbar(h, ax=a, fraction=0.02, pad=0.01)
    if shared:
        cb = fig.colorbar(h, ax=ax, fraction=0.02, pad=0.01)
        cb.set_label(('log10 ' if log else '') + key)
    fig.suptitle(title or f'{key}, z-mean over valid voxels — {"ONE colour scale for all worms" if shared else "each worm auto-scaled (2–98 %), as in the QC report"}',
                 fontsize=10)
    return fig


def fig_distributions(W):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    nulls = []
    for n, Wi in W.items():
        c = GROUP_COLORS[Wi['group']]
        for a, x in ((ax[0], Wi['snr_all'][candidates(Wi)]), (ax[1], _v(Wi, 'excess_snr')),
                     (ax[2], _v(Wi, 'sd_slow'))):
            x = np.sort(x[np.isfinite(x)])
            a.plot(x, np.linspace(0, 1, x.size), color=c, lw=1.3, alpha=0.85)
        nulls.append(Wi['f_null'])
    a = ax[0]
    a.axvline(np.median(nulls), color='0.4', ls=':', lw=1); a.axvline(0.6, color='crimson', ls=':', lw=1)
    a.text(np.median(nulls), 0.03, ' white\n noise', fontsize=7, color='0.4', ha='right')
    a.text(0.6, 0.03, ' cut 0.6', fontsize=7, color='crimson')
    a.set_xscale('log'); a.set_xlabel('snr_map (all artifact-clean tissue voxels)'); a.set_ylabel('cumulative fraction')
    a.set_title('(a) snr: GFP controls sit just above the white-noise\nvalue; sensors have a long tail', fontsize=9)
    a = ax[1]
    a.set_xscale('symlog', linthresh=0.1); a.axvline(0, color='0.4', ls=':', lw=1)
    a.set_xlabel('excess snr = slow variance / white-noise variance (valid)')
    a.set_title('(b) the same, noise floor subtracted\n(kink at 0.1 = the 0.6 cut on valid voxels)', fontsize=9)
    a = ax[2]
    a.set_xscale('log'); a.set_xlabel('SD of the slow (0.3 Hz) dR/R0, valid voxels')
    a.set_title('(c) the numerator alone, in dR/R0 units\n(amplitude-carrying)', fontsize=9)
    for g in GLAB:
        ax[0].plot([], [], color=GROUP_COLORS[g], label=GLAB[g])
    ax[0].legend(fontsize=8, frameon=False, loc='center right')
    fig.tight_layout()
    return fig


def threshold_table(W, thresholds=(0.6, 1.0, 1.5, 2.0, 3.0)) -> pd.DataFrame:
    """Fraction of artifact-clean tissue voxels above each snr threshold, and the pooled-control 99th percentile."""
    ctrl = np.concatenate([W[n]['snr_all'][candidates(W[n])] for n in W if W[n]['group'] == 'gfp'])
    c99 = float(np.nanpercentile(ctrl, 99))
    rows = []
    for n, Wi in W.items():
        x = Wi['snr_all'][candidates(Wi)]
        rows.append(dict(worm=n, group=Wi['group'], **{f'>{t:g}': float(np.mean(x > t)) for t in thresholds},
                         **{'>ctrl99': float(np.mean(x > c99))}))
    out = pd.DataFrame(rows).set_index('worm')
    out.attrs['ctrl99'] = c99
    return out


# ----------------------------------------------------------------------------- 4. numerator vs denominator
def fig_num_den(W, examples=None):
    examples = examples or [next(n for n in W if W[n]['group'] == g) for g in ('g5ht', 'gfp')]
    fig, ax = plt.subplots(1, len(examples) + 1, figsize=(4.2 * (len(examples) + 1), 3.8))
    for a, n in zip(ax, examples):
        Wi = W[n]
        x, y = np.log10(_v(Wi, 'sd_fast')), np.log10(_v(Wi, 'sd_slow'))
        m = np.isfinite(x) & np.isfinite(y)
        a.hexbin(x[m], y[m], gridsize=60, bins='log', cmap='Greys', mincnt=1)
        xx = np.linspace(np.percentile(x[m], 0.5), np.percentile(x[m], 99.5), 10)
        for s in (0.47, 1, 2, 4):
            a.plot(xx, xx + 0.5 * np.log10(s), color='crimson' if s == 0.47 else '0.4', lw=0.8, ls='--')
            a.text(xx[-1], xx[-1] + 0.5 * np.log10(s), f' snr {s:g}', fontsize=7, va='center')
        a.set_xlabel('log10 SD fast residual (denominator)'); a.set_ylabel('log10 SD slow part (numerator)')
        a.set_title(f'{n} ({GLAB[Wi["group"]]})', fontsize=9, color=GROUP_COLORS[Wi['group']])
    a = ax[-1]
    rows = []
    for n, Wi in W.items():
        ls = np.log(_v(Wi, 'snr_stored'))
        r_num = spearmanr(ls, _v(Wi, 'sd_slow'), nan_policy='omit')[0]
        r_den = spearmanr(ls, _v(Wi, 'sd_fast'), nan_policy='omit')[0]
        rows.append((n, Wi['group'], r_num, r_den))
    for i, (n, g, rn, rd) in enumerate(rows):
        a.plot([0, 1], [rn, rd], '-o', color=GROUP_COLORS[g], ms=4, lw=1, alpha=0.8)
    a.set_xticks([0, 1], ['with slow SD\n(numerator)', 'with fast SD\n(denominator)'])
    a.axhline(0, color='0.6', lw=0.6); a.set_ylabel('Spearman ρ with snr across voxels'); a.set_xlim(-0.4, 1.4)
    a.set_title('which half makes the map?', fontsize=9)
    fig.tight_layout()
    return fig, pd.DataFrame(rows, columns=['worm', 'group', 'rho_slowSD', 'rho_fastSD']).set_index('worm')


ANAT_KEYS = {'rfp_ref': 'RFP level (expression)', 'R0': 'R0 (baseline G/R)', 'coherence_map': 'local coherence',
             'noise_map': 'fast noise SD', 'weight': 'weight (1/noise²)', 'rfp_excess': 'RFP excess noise',
             'nuisance_var_frac': 'nuisance var. fraction', 'bad_sample_frac': 'bad-sample fraction'}


def anatomy_corr(W) -> pd.DataFrame:
    """Spearman ρ across valid voxels between snr and the other preprocess maps (read lazily, small arrays)."""
    from g5ht_processing.preproc import io
    from ..common.registry import ALL

    out = {}
    for n, Wi in W.items():
        pp = io.load_preprocessed(io.out_dir_from(ALL[n].nd2))
        v = Wi['valid'] & np.isfinite(Wi['snr_stored'])
        s = Wi['snr_stored'][v]
        row = {}
        for k, lab in ANAT_KEYS.items():
            try:
                m = np.asarray(pp.R0_primary if k == 'R0' else getattr(pp, k), np.float32)
            except AttributeError:
                continue
            if m.shape != v.shape:
                continue
            row[lab] = spearmanr(s, m[v], nan_policy='omit')[0]
        out[n] = row
    return pd.DataFrame(out).T


def fig_heat(df, title, vmax=1.0, cmap='RdBu_r', W=None):
    fig, a = plt.subplots(figsize=(1.1 + 0.75 * df.shape[1], 0.35 * df.shape[0] + 1.6))
    h = a.imshow(df.to_numpy(float), cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto')
    a.set_xticks(range(df.shape[1]), df.columns, rotation=40, ha='right', fontsize=8)
    a.set_yticks(range(df.shape[0]), df.index, fontsize=8)
    if W is not None:
        for t in a.get_yticklabels():
            t.set_color(GROUP_COLORS[W[t.get_text()]['group']])
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            x = df.iat[i, j]
            if np.isfinite(x):
                a.text(j, i, f'{x:.2f}', ha='center', va='center', fontsize=6.5, color='w' if abs(x) > 0.6 * vmax else 'k')
    fig.colorbar(h, ax=a, fraction=0.04)
    a.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 5. stability
def fig_reliability(W, examples=None):
    examples = examples or [next(n for n in W if W[n]['group'] == g) for g in ('g5ht', 'gfp')]
    fig, ax = plt.subplots(1, len(examples) + 1, figsize=(4.2 * (len(examples) + 1), 3.8))
    for a, n in zip(ax, examples):
        Wi = W[n]
        x, y = np.log10(_v(Wi, 'snr_A')), np.log10(_v(Wi, 'snr_B'))
        m = np.isfinite(x) & np.isfinite(y)
        a.hexbin(x[m], y[m], gridsize=60, bins='log', cmap='Greys', mincnt=1)
        lim = np.percentile(np.r_[x[m], y[m]], [0.5, 99.5])
        a.plot(lim, lim, color='crimson', lw=0.8, ls='--')
        a.set_xlabel('log10 snr, first half'); a.set_ylabel('log10 snr, second half')
        a.set_title(f'{n}: r = {np.corrcoef(x[m], y[m])[0, 1]:.2f}', fontsize=9, color=GROUP_COLORS[Wi['group']])
    a = ax[-1]
    sm = summary(W)
    for i, (n, r) in enumerate(sm.iterrows()):
        a.bar(i, r['split_half_r'], color=GROUP_COLORS[r['group']], width=0.7)
    a.set_xticks(range(len(sm)), sm.index, rotation=60, fontsize=7)
    a.set_ylabel('split-half r of log snr across voxels'); a.set_ylim(0, 1)
    a.set_title('spatial reliability of the map', fontsize=9)
    fig.tight_layout()
    return fig


def fig_pre_post(W):
    sens = [n for n in W if W[n]['enc'] is not None]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    a = ax[0]
    for i, n in enumerate(sens):
        Wi = W[n]
        pre, post = _q(_v(Wi, 'snr_pre'), 50), _q(_v(Wi, 'snr_post'), 50)
        a.plot([0, 1], [pre, post], '-o', color=GROUP_COLORS[Wi['group']], lw=1, ms=4)
        a.text(1.03, post, n, fontsize=7, va='center')
    for n, Wi in W.items():
        if Wi['enc'] is None:
            a.plot([1], [_q(_v(Wi, 'snr_window'), 50)], 's', color=GROUP_COLORS[Wi['group']], ms=4)
    a.axhline(np.median([W[n]['f_null'] for n in W]), color='0.5', ls=':', lw=1)
    a.set_xticks([0, 1], ['pre-encounter', 'post-encounter\n(analysis window)'])
    a.set_xlim(-0.3, 1.5); a.set_ylabel('median snr (valid voxels)')
    a.set_title('(a) snr computed on each segment alone\n(squares: controls, whole recording)', fontsize=9)
    a = ax[1]
    for n, Wi in W.items():
        x, y = _v(Wi, 'snr_stored'), _v(Wi, 'frac_vslow')
        e = np.nanpercentile(x, np.linspace(0, 100, 11))
        b = np.clip(np.searchsorted(e, x, side='right') - 1, 0, 9)
        a.plot(np.arange(10) + 0.5, [np.nanmedian(y[b == k]) for k in range(10)], '-', color=GROUP_COLORS[Wi['group']],
               lw=1.2, alpha=0.85)
    a.set_xlabel('snr decile (within worm)'); a.set_ylabel('fraction of slow variance below 0.01 Hz')
    a.set_ylim(0, 1)
    a.set_title('(b) how much of the numerator is drift / step-like\n(periods > 100 s)', fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 6. composition of the slow variance
REG_LABELS = {'drift': 'drift (t, t²)', 'global': 'whole-worm level', 'behaviour': 'velocity + speed (leaky)',
              'artifact': 'RFP modes + posture PCs', 'all': 'all together'}


def by_decile(W, keys, n_bins=10) -> pd.DataFrame:
    rows = []
    for n, Wi in W.items():
        x = _v(Wi, 'snr_stored')
        e = np.nanpercentile(x, np.linspace(0, 100, n_bins + 1))
        b = np.clip(np.searchsorted(e, x, side='right') - 1, 0, n_bins - 1)
        for k in keys:
            y = _v(Wi, k)
            for d in range(n_bins):
                rows.append(dict(worm=n, group=Wi['group'], key=k, decile=d, value=float(np.nanmedian(y[b == d]))))
    return pd.DataFrame(rows)


def fig_composition(W):
    keys = [f'r2_{k}' for k in S.REG_SETS]
    df = by_decile(W, keys)
    fig, ax = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 3.4), sharey=True)
    for a, k in zip(ax, keys):
        d = df[df.key == k]
        for n, dn in d.groupby('worm'):
            a.plot(dn.decile + 0.5, dn.value, color=GROUP_COLORS[dn.group.iat[0]], lw=0.8, alpha=0.45)
        for g, dg in d.groupby('group'):
            mu = dg.groupby('decile').value.mean()
            a.plot(mu.index + 0.5, mu.values, color=GROUP_COLORS[g], lw=2.5, label=GLAB[g])
        a.axhline(0, color='0.6', lw=0.6)
        a.set_title(REG_LABELS[k[3:]], fontsize=9); a.set_xlabel('snr decile (within worm)')
    ax[0].set_ylabel('R² of the slow trace\n(median per decile)')
    ax[0].set_ylim(-0.6, 0.8)
    fig.suptitle('analysis window; drift in-sample, the others out-of-fold (fluctuations within held-out blocks); '
                 'axis clipped at −0.6 (ctrl001 reaches −1.3)', fontsize=8)
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig, df


def fig_decile_traces(W, names):
    fig, ax = plt.subplots(len(names), 1, figsize=(11, 1.9 * len(names)), sharex=False)
    ax = np.atleast_1d(ax)
    cols = plt.cm.magma(np.linspace(0.1, 0.85, S.N_DECILES))
    for a, n in zip(ax, names):
        Wi = W[n]
        t = Wi['t_s'] - (Wi['t_s'][Wi['enc']] if Wi['enc'] is not None else 0)
        for d in range(S.N_DECILES):
            a.plot(t, Wi['decile_traces'][d], color=cols[d], lw=0.9)
        if Wi['enc'] is not None:
            a.axvline(0, color='0.3', lw=0.6, ls='--')
        a.set_ylabel('dR/R0', fontsize=8)
        a.set_title(f'{n}: mean slow trace of each snr decile (dark = low snr, light = high)', fontsize=8,
                    color=GROUP_COLORS[Wi['group']], loc='left')
    ax[-1].set_xlabel('time from encounter (s; controls: from start)')
    fig.tight_layout()
    return fig


def decile_shape_table(W) -> pd.DataFrame:
    """Is a high-snr voxel a bigger copy of the same trace, or a different trace?  Per worm: r of each decile's mean
    slow trace with the top decile's, and its SD relative to the top decile's (analysis window, good frames)."""
    rows = []
    for n, Wi in W.items():
        m = Wi['window'] & Wi['frame_ok']
        D = Wi['decile_traces'][:, m]
        top = D[-1]
        for d in range(D.shape[0]):
            ok = np.isfinite(D[d]) & np.isfinite(top)
            rows.append(dict(worm=n, group=Wi['group'], decile=d, r_with_top=float(np.corrcoef(D[d, ok], top[ok])[0, 1]),
                             sd_rel_top=float(np.std(D[d, ok]) / np.std(top[ok]))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 7. use downstream: selection
def selection_test(W, quantiles=QUANTILES) -> pd.DataFrame:
    """Select voxels by snr (top 1-q of valid voxels), evaluate speed coupling on the SECOND half of the analysis
    window. Selection on the whole-recording snr (which contains that half) vs on the first-half snr (independent of
    it). Readouts: median slope (dR/R0 per speed unit; amplitude-carrying) and median r."""
    rows = []
    for n, Wi in W.items():
        v = Wi['valid'] & np.isfinite(Wi['snr_stored'])
        bB, rB, bA = Wi['b_speed_B'][v], Wi['r_speed_B'][v], Wi['b_speed_A'][v]
        for sel_key, lab in (('snr_stored', 'whole recording (includes test half)'), ('snr_A', 'first half only (independent)')):
            s = Wi[sel_key][v]
            for q in quantiles:
                keep = s >= np.nanpercentile(s, 100 * q)
                rows.append(dict(worm=n, group=Wi['group'], selected_by=lab, q=q, n=int(keep.sum()),
                                 slope_B=float(np.nanmedian(bB[keep])), r_B=float(np.nanmedian(rB[keep])),
                                 slope_A=float(np.nanmedian(bA[keep]))))
    return pd.DataFrame(rows)


def fig_selection(sel, W):
    sd_speed = {n: float(np.nanstd(W[n]['speed_k'])) for n in W}
    sel = sel.assign(gain=sel.slope_B * sel.worm.map(sd_speed))        # dR/R0 per 1 SD of the speed kernel
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, (col, lab) in zip(ax[:2], (('gain', 'speed gain on the held-out half\n(dR/R0 per SD of speed kernel)'),
                                      ('r_B', 'speed r on the held-out half'))):
        for (g, by), d in sel.groupby(['group', 'selected_by']):
            mu = d.groupby('q')[col].mean()
            a.plot(mu.index, mu.values, '-o' if 'first' in by else '--s', color=GROUP_COLORS[g], ms=4, lw=1.6,
                   label=f'{GLAB[g]} · {by}')
        for (n, by), d in sel[sel.selected_by.str.startswith('first')].groupby(['worm', 'selected_by']):
            a.plot(d.q, d[col], color=GROUP_COLORS[W[n]['group']], lw=0.6, alpha=0.35)
        a.axhline(0, color='0.6', lw=0.6)
        a.set_xlabel('snr quantile threshold (0 = all valid voxels)'); a.set_ylabel(lab, fontsize=8)
    ax[0].legend(fontsize=6.5, frameon=False)
    ax[0].set_title('(a) amplitude of the speed coupling', fontsize=9)
    ax[1].set_title('(b) scale-free strength', fontsize=9)
    a = ax[2]
    d = sel[sel.selected_by.str.startswith('first')]
    piv = d.pivot_table(index='q', columns='group', values='gain', aggfunc=lambda x: np.mean(np.abs(x)))
    a.plot(piv.index, piv['g5ht'] / piv['gfp'], '-o', color='k', ms=4)
    a.set_xlabel('snr quantile threshold'); a.set_ylabel('|gain| sensor / |gain| control')
    a.set_title('(c) group contrast vs selection stringency', fontsize=9)
    fig.tight_layout()
    return fig, sel


# ----------------------------------------------------------------------------- ROIs
def roi_table(W) -> pd.DataFrame:
    from g5ht_processing.preproc import io
    from g5ht_processing.preproc.access import roi_masks
    from ..common.registry import ALL

    rows = []
    for n, Wi in W.items():
        od = io.out_dir_from(ALL[n].nd2)
        pp = io.load_preprocessed(od)
        bin_hw = int(pp.meta.get('params', {}).get('bin_hw', 3))
        try:
            masks, _, _ = roi_masks(od, Wi['valid'].shape, bin_hw)
        except Exception:  # noqa: BLE001
            masks = {}
        if pp.has('null_mask'):
            masks = dict(masks, null_region=np.asarray(pp.null_mask, bool))
        c = candidates(Wi)
        for roi, m in masks.items():
            mm = m & c
            if mm.sum() < 20:
                continue
            x = Wi['snr_all'][mm]
            rows.append(dict(worm=n, group=Wi['group'], roi=roi, n=int(mm.sum()), median_snr=float(np.nanmedian(x)),
                             frac_gt1=float(np.mean(x > 1)), median_sd_slow=float(np.nanmedian(Wi['sd_slow'][m & Wi['valid']]))))
    return pd.DataFrame(rows)
