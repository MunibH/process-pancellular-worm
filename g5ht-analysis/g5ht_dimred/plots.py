"""Visual evaluation of decompositions. Every function returns a matplotlib Figure.

Spatial maps are shown as signed maximum-|value| projections (z-MIP: H x W "top" view; y-MIP:
Z x W "side" view) over the RFP anatomy, in dR/R0 per unit time course, with symmetric limits.
"""
from __future__ import annotations

import sys
import warnings

import matplotlib

if 'matplotlib.pyplot' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.signal import welch  # noqa: E402

from .constants import EPOCH_COLORS, METHOD_LABELS  # noqa: E402

DIV = 'RdBu_r'


# ======================================================================== helpers
def _q():
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter('ignore')
    return w


def signed_mip(vol: np.ndarray, axis: int) -> np.ndarray:
    """Value with the largest |value| along ``axis`` (NaN-aware)."""
    v = np.where(np.isfinite(vol), vol, 0.0)
    idx = np.argmax(np.abs(v), axis=axis)
    out = np.take_along_axis(v, np.expand_dims(idx, axis), axis).squeeze(axis)
    allnan = ~np.isfinite(vol).any(axis)
    out = out.astype(float)
    out[allnan] = np.nan
    return out


def _anat_mip(d, axis):
    if d.anat is None:
        return None
    w = _q()
    try:
        a = np.nanmax(np.where(d.tissue, d.anat, np.nan), axis=axis)
    finally:
        w.__exit__(None, None, None)
    return a


def show_map(ax, d, values, axis=0, vlim=None, cmap=DIV, title=None, signed=True, cbar=False):
    """Draw one projection of a (V,) map on ``ax`` over the anatomy."""
    vol = d.to_volume(np.asarray(values, np.float32))
    img = signed_mip(vol, axis) if signed else np.nanmax(vol, axis=axis)
    anat = _anat_mip(d, axis)
    if anat is not None:
        lo, hi = np.nanpercentile(anat, [2, 99.5]) if np.isfinite(anat).any() else (0, 1)
        ax.imshow(np.nan_to_num(anat, nan=lo), cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    if vlim is None:
        fin = np.abs(img[np.isfinite(img)])
        vlim = float(np.percentile(fin, 99)) if fin.size else 1.0
    lo = -vlim if signed else (np.nanpercentile(img, 1) if np.isfinite(img).any() else 0)
    im = ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=lo, vmax=vlim, interpolation='nearest',
                   alpha=0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.03)
    return im


def _mark_time(ax, d, t=None):
    t = d.t_s if t is None else t
    if d.encounter_frame is not None:
        ax.axvline(t[d.encounter_frame], color='k', lw=1)
    bad = ~d.fit_rows
    if bad.any():
        dd = np.diff(np.r_[0, bad.astype(int), 0])
        for s, e in zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)):
            ax.axvspan(t[s], t[min(e, len(t) - 1)], color='crimson', alpha=0.12, lw=0)


def _tc(x):
    return np.abs(x) if np.iscomplexobj(x) else x


# ======================================================================== dimensionality
def fig_dimensionality(null: dict, svcas: dict, cv: dict, choice: dict):
    """Eigen spectrum vs shuffle null, SVCA reliable variance (joint/pre/post), bi-CV R^2 vs rank."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    n = len(null['eig_frac'])
    x = np.arange(1, n + 1)
    ax[0].semilogy(x, null['eig_frac'], 'o-', ms=3, label='data')
    ax[0].fill_between(x, 1e-9, null['null95'], color='0.7', alpha=0.5, label='shuffle null (95%)')
    ax[0].set(xlabel='component', ylabel='eigenvalue fraction',
              title=f"PCA spectrum · PR={null['participation_ratio']:.1f} · parallel-analysis rank={null['n_significant']}")
    ax[0].legend(fontsize=8)
    for key, s in svcas.items():
        if not len(s.get('reliable', [])):
            continue
        xs = np.arange(1, len(s['reliable']) + 1)
        c = EPOCH_COLORS.get(key, '0.3')
        ax[1].semilogy(xs, np.clip(s['reliable'], 1e-6, None), 'o-', ms=3, color=c,
                       label=f"{key}: plateau rank {s.get('n_plateau', '?')}, reliable dims "
                             f"{s['n_reliable']}{'+' if s.get('saturated') else ''}, shared {100 * s.get('shared_frac', np.nan):.0f}%")
        ax[1].semilogy(xs, np.clip(s['null95'], 1e-6, None), ':', color=c, lw=1)
    ax[1].set(xlabel='SVCA dimension', ylabel='reliable variance (held-out)',
              title='SVCA reliable variance (dotted = null 95%); rank = 95% plateau')
    ax[1].legend(fontsize=8)
    for key in ('joint', 'pre', 'post'):
        if key in cv and np.any(cv[key]):
            c = EPOCH_COLORS.get(key, '0.3')
            ax[2].plot(cv['ranks'], cv[key], 'o-', ms=3, color=c, label=f'{key}')
            if key in cv.get('ceiling', {}):
                ax[2].axhline(cv['ceiling'][key], color=c, ls='--', lw=0.8)
    ax[2].axvline(choice['rank'], color='k', lw=1, label=f"chosen rank {choice['rank']}")
    ax[2].set(xlabel='PCA rank', ylabel='bi-cross-validated R²',
              title='Held-out reconstruction (dashed = SVCA shared-variance ceiling)')
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_epoch_capture(ec: dict):
    """Joint-subspace capture of each epoch's held-out structure, relative to an epoch-only fit."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ranks = ec['ranks']
    for j, e in enumerate(('pre', 'post')):
        for w, v in ec['ratio'].items():
            ax[j].plot(ranks, v[e], 'o-', ms=3, label=w)
        ax[j].axhline(1, color='k', lw=0.8)
        top = max([1.3] + [float(np.nanmax(v[e])) + 0.1 for v in ec['ratio'].values() if np.isfinite(v[e]).any()])
        ax[j].set(xlabel='rank', ylabel='R²(joint) / R²(epoch-only)', ylim=(0, top),
                  title=f'{e}-encounter capture (>1: epoch-only fit overfits its short data)')
        ax[j].legend(fontsize=8)
    for w, ang in ec['angles_deg'].items():
        for e, a in ang.items():
            ax[2].plot(np.arange(1, len(a) + 1), a, label=f'{w} vs {e}-only', color=EPOCH_COLORS[e],
                       ls={'none': ':', 'equal_variance': '--', 'union': '-'}.get(w, '-.'))
    ax[2].set(xlabel='principal angle #', ylabel='degrees', title='Angles: epoch-only vs joint subspace')
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    return fig


# ======================================================================== component gallery
def fig_gallery(d, dec, comps=None, reliability=None, flags=None, behavior: str = None, per_fig: int = 6):
    """One row per component: time course | PSD | top view | side view | ROI profile + stats.
    Returns a list of figures (pages)."""
    from .compare import roi_profile
    comps = list(range(min(dec.k, 12))) if comps is None else list(comps)
    S = dec.spatial(d)
    prof = roi_profile(d, dec) if d.roi is not None else None
    C = dec.corr_maps(d, comps)
    pages = []
    for p0 in range(0, len(comps), per_fig):
        sub = comps[p0:p0 + per_fig]
        fig = plt.figure(figsize=(22, 2.6 * len(sub)))
        gs = fig.add_gridspec(len(sub), 7, width_ratios=[3.0, 0.9, 2.1, 2.1, 2.1, 1.3, 1.3], wspace=0.3, hspace=0.45)
        for r, i in enumerate(sub):
            ax = fig.add_subplot(gs[r, 0])
            tc = _tc(dec.temporal[:, i])
            ax.plot(d.t_s, tc, lw=0.7, color='tab:blue')
            if behavior and behavior in d.behavior:
                b = d.behavior[behavior]
                ax2 = ax.twinx()
                ax2.plot(d.t_s[:len(b)], b, lw=0.6, color='tab:orange', alpha=0.6)
                ax2.set_yticks([])
            _mark_time(ax, d)
            ax.set_ylabel(dec.labels[i] if dec.labels else f'c{i + 1}', fontsize=9)
            if r == len(sub) - 1:
                ax.set_xlabel('time (s)')
            # PSD
            axp = fig.add_subplot(gs[r, 1])
            x = np.nan_to_num(tc[d.fit_rows] - np.nanmean(tc[d.fit_rows]))
            f, pw = welch(x, fs=d.fps, nperseg=min(256, len(x)))
            axp.semilogy(f, pw, lw=0.8)
            axp.set_xlim(0, d.fps / 2)
            axp.tick_params(labelsize=7)
            if r == len(sub) - 1:
                axp.set_xlabel('Hz', fontsize=8)
            # maps
            vals = np.real(S[i]) if np.iscomplexobj(S) else S[i]
            fin = np.abs(vals[np.isfinite(vals)])
            vlim = float(np.percentile(fin, 99)) if fin.size else 1
            show_map(fig.add_subplot(gs[r, 2]), d, vals, 0, vlim, title='loading, top (dR/R0)' if r == 0 else None)
            show_map(fig.add_subplot(gs[r, 3]), d, vals, 1, vlim, title='loading, side' if r == 0 else None)
            cm = C[comps.index(i)]
            show_map(fig.add_subplot(gs[r, 4]), d, cm, 0, max(0.2, float(np.nanpercentile(np.abs(cm), 99.5))),
                     title='voxel–component r, top' if r == 0 else None)
            # ROI profile
            axr = fig.add_subplot(gs[r, 5])
            if prof is not None and prof.shape[1]:
                vv = prof.iloc[i].to_numpy()
                axr.barh(range(len(vv)), vv, color=np.where(vv >= 0, '#c44e52', '#4c72b0'))
                axr.set_yticks(range(len(vv)), [c.replace('_', ' ')[:16] for c in prof.columns], fontsize=6.5)
                axr.set_xlim(-1.05, 1.05)
                axr.invert_yaxis()
                axr.tick_params(labelsize=6)
            else:
                axr.axis('off')
            # stats text
            axt = fig.add_subplot(gs[r, 6])
            axt.axis('off')
            lines = [f've {100 * dec.ve_solo[i]:.1f}%']
            for e in ('pre', 'post'):
                if e in dec.ve_epoch:
                    lines.append(f've {e} {100 * dec.ve_epoch[e]["solo"][i]:.1f}%')
            if reliability:
                sh = reliability.get('split_half', {}).get('spatial_r')
                bs = reliability.get('bootstrap', {}).get('median_r')
                if sh is not None:
                    lines.append(f'split-half r {sh[i]:.2f}')
                if bs is not None:
                    lines.append(f'bootstrap r {bs[i]:.2f}')
            if 'stability' in dec.extras:
                lines.append(f'ICA stability {dec.extras["stability"][i]:.2f}')
            if flags and flags[i]:
                lines.append('⚠ ' + '\n⚠ '.join(flags[i][:3]))
            axt.text(0, 1, '\n'.join(lines), va='top', fontsize=7.5,
                     color='firebrick' if (flags and flags[i]) else 'black')
        fig.suptitle(f'{METHOD_LABELS.get(dec.method, dec.method)} components '
                     f'(maps: dR/R0 per unit time course; black line = encounter, red = bad frames)')
        fig.subplots_adjust(top=1 - 0.45 / (2.6 * len(sub)), bottom=0.35 / (2.6 * len(sub)), left=0.05, right=0.98)
        pages.append(fig)
    return pages


# ======================================================================== reliability / screens
def fig_reliability(dec, rel: dict):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    k = dec.k
    x = np.arange(k)
    sh = rel.get('split_half', {})
    if sh:
        ax[0].bar(x - 0.2, sh['spatial_r'], 0.4, label='spatial')
        ax[0].bar(x + 0.2, sh['temporal_r'], 0.4, label='temporal')
        ax[0].legend(fontsize=8)
    ax[0].set(title='split-half reproducibility |r|', ylim=(0, 1.05), xlabel='component')
    bs = rel.get('bootstrap', {})
    if bs:
        ax[1].bar(x, bs['median_r'], yerr=[bs['median_r'] - bs['p10_r'], np.zeros(k)], capsize=2)
    ax[1].set(title='block-bootstrap stability (median, 10th pct)', ylim=(0, 1.05), xlabel='component')
    if sh.get('principal_angles_deg') is not None:
        a = sh['principal_angles_deg']
        ax[2].plot(np.arange(1, len(a) + 1), a, 'o-', ms=3)
    ax[2].set(title='principal angles between split-half subspaces', xlabel='#', ylabel='deg', ylim=(0, 90))
    for a in ax:
        a.axhline(0.5, color='firebrick', lw=0.6, ls=':') if a is not ax[2] else None
    fig.tight_layout()
    return fig


def fig_qc(dec, qc: dict, spatial: dict, spectral: dict):
    fig, ax = plt.subplots(1, 2, figsize=(14, 0.35 * dec.k + 2.2), gridspec_kw={'width_ratios': [1.3, 1]})
    if qc['names']:
        im = ax[0].imshow(np.abs(qc['r_hp']), cmap='magma', vmin=0, vmax=1, aspect='auto')
        ax[0].set_xticks(range(len(qc['names'])), qc['names'], rotation=40, ha='right', fontsize=8)
        ax[0].set_yticks(range(dec.k), dec.labels, fontsize=7)
        plt.colorbar(im, ax=ax[0], fraction=0.03, label='|r| (high-passed) with QC trace')
    ax[0].set_title('time courses vs preprocessing QC traces (global_gfp = population signal, info only)')
    y = np.arange(dec.k)
    ax[1].barh(y - 0.25, spatial['edge_ratio'], 0.25, label='edge ratio (low = edge)')
    ax[1].barh(y, np.nan_to_num(spatial['instability_r']), 0.25, label='r(|map|, registration instability)')
    ax[1].barh(y + 0.25, spectral['drift_frac'], 0.25, label='power < 0.005 Hz')
    ax[1].set_yticks(y, dec.labels, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].legend(fontsize=7)
    ax[1].set_title('spatial / spectral screens')
    fig.tight_layout()
    return fig


def fig_r2_map(d, r2_vox, title='bi-CV R² per voxel'):
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.4), gridspec_kw={'width_ratios': [2.2, 2.2, 1]})
    v = np.clip(r2_vox, -0.5, 1)
    show_map(ax[0], d, v, 0, 1, cmap='viridis', signed=False, title='top (max over z)')
    show_map(ax[1], d, v, 1, 1, cmap='viridis', signed=False, title='side (max over y)', cbar=True)
    ax[2].hist(np.clip(r2_vox, -0.5, 1), 60)
    ax[2].set(title=title, xlabel='R²')
    fig.tight_layout()
    return fig


def fig_state_space(d, dec, comps=(0, 1, 2)):
    t = d.t_s - (d.t_s[d.encounter_frame] if d.encounter_frame is not None else 0)
    X = np.real(dec.temporal[:, list(comps)])
    ok = d.fit_rows
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (i, j) in zip(ax, ((0, 1), (0, 2))):
        if X.shape[1] <= j:
            a.axis('off')
            continue
        sc = a.scatter(X[ok, i], X[ok, j], c=t[ok], s=3, cmap='coolwarm')
        a.plot(X[ok, i], X[ok, j], lw=0.2, color='0.6')
        a.set(xlabel=dec.labels[comps[i]], ylabel=dec.labels[comps[j]])
    plt.colorbar(sc, ax=ax, label='s from encounter')
    fig.suptitle('state-space trajectory')
    return fig


# ======================================================================== DMD
def fig_dmd(d, dmd, sweep: dict = None, dmd_epochs: dict = None):
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    th = np.linspace(0, 2 * np.pi, 200)
    ax[0].plot(np.cos(th), np.sin(th), 'k', lw=0.6)
    sets = {'joint': dmd, **(dmd_epochs or {})}
    for name, dm in sets.items():
        lam = dm.extras['lam']
        c = EPOCH_COLORS.get(name, '0.2')
        if name == 'joint' and 'boot_lam' in dm.extras:
            bl = np.asarray(dm.extras['boot_lam'])
            ax[0].scatter(bl.real.ravel(), bl.imag.ravel(), s=2, color='0.75')
        ax[0].scatter(lam.real, lam.imag, s=25, color=c, label=name, edgecolor='k', lw=0.3)
        ax[1].scatter(dm.extras['freq_hz'], 1 / np.where(np.isfinite(dm.extras['tau_s']), dm.extras['tau_s'], np.inf),
                      s=np.clip(dm.extras['amplitude'] / np.max(dm.extras['amplitude']) * 80, 5, 80), color=c, label=name)
        ax[2].bar(np.arange(len(dm.extras['freq_hz'])) + (0.25 if name == 'post' else -0.25 if name == 'pre' else 0),
                  dm.extras['amplitude'], 0.25, color=c, label=name)
    ax[0].set(aspect='equal', title='discrete eigenvalues (grey = bootstrap)', xlabel='Re λ', ylabel='Im λ')
    ax[0].set_xlim(0.6, 1.1)
    ax[0].set_ylim(-0.3, 0.3)
    ax[0].legend(fontsize=8)
    ax[1].axhline(0, color='k', lw=0.6)
    ax[1].set(xlabel='frequency (Hz)', ylabel='decay rate 1/τ (1/s; <0 growing)', title='continuous-time spectrum')
    ax[2].set(xlabel='mode', ylabel='amplitude', title='mode amplitudes')
    ax[2].legend(fontsize=8)
    if sweep:
        ax[3].plot(sweep['ranks'], sweep['gain'], 'o-')
        ax[3].axhline(0, color='k', lw=0.6)
        ax[3].axvline(sweep['best_rank'], color='firebrick', lw=0.8)
        ax[3].set(xlabel='DMD rank', ylabel='held-out R² gain over best baseline',
                  title=f"DMD rank: {sweep.get('horizon_s', 5):g}-s-ahead prediction vs persistence/AR(1)")
    fig.tight_layout()
    return fig


def fig_dmd_modes(d, dmd, n: int = 4):
    n = min(n, dmd.k)
    fig, ax = plt.subplots(n, 3, figsize=(16, 2.6 * n), squeeze=False,
                           gridspec_kw={'width_ratios': [2, 2, 3]})
    S = dmd.spatial(d)
    for i in range(n):
        mag = np.abs(S[i])
        show_map(ax[i, 0], d, mag, 0, None, cmap='magma', signed=False, title=f'{dmd.labels[i]} |mode|')
        ph = np.where(mag > np.percentile(mag, 50), np.angle(S[i]), np.nan)
        show_map(ax[i, 1], d, ph, 0, np.pi, cmap='twilight', signed=True, title='phase (rad, top half |mode|)')
        ax[i, 2].plot(d.t_s, np.abs(dmd.temporal[:, i]), lw=0.7)
        _mark_time(ax[i, 2], d)
        ax[i, 2].set_ylabel('|activity|', fontsize=8)
        f, tau = dmd.extras['freq_hz'][i], dmd.extras['tau_s'][i]
        ax[i, 2].set_title(f'f = {f:.4f} Hz · τ = {tau:.0f} s', fontsize=9)
    fig.tight_layout()
    return fig


# ======================================================================== complex PCA
def fig_cpca(d, cp, props: list):
    n = len(props)
    fig, ax = plt.subplots(n, 4, figsize=(19, 2.9 * n), squeeze=False,
                           gridspec_kw={'width_ratios': [2, 2, 1.6, 2.4]})
    S = cp.spatial(d)
    for r, pr in enumerate(props):
        m = pr['mode']
        show_map(ax[r, 0], d, np.abs(cp.spatial_scaled[m]), 0, None, cmap='magma', signed=False,
                 title=f'{cp.labels[m]} amplitude (SNR units)')
        lag = np.where(pr['used'], pr['lag_s'], np.nan)
        lim = float(np.nanpercentile(np.abs(lag), 98)) if np.isfinite(lag).any() else 1
        show_map(ax[r, 1], d, lag, 0, lim, cmap='coolwarm', title='lag (s; red = later)', cbar=True)
        ph = np.angle(S[m])
        u = pr['used']
        amp_s = np.abs(cp.spatial_scaled[m])
        ax[r, 2].scatter(d.ap_um[u], ph[u], s=1, alpha=0.3, c=amp_s[u], cmap='magma')
        o = np.argsort(d.ap_um[u])
        ax[r, 2].plot(d.ap_um[u][o], pr['pred_phase'][u][o], 'c.', ms=1.5)
        title = (f"{pr['model']}: v = {pr['speed_um_s']:.1f} um/s [{pr['ci95'][0]:.1f}, {pr['ci95'][1]:.1f}] · "
                 f"R={pr['R']:.2f} (lin {pr['R_linear']:.2f}, src {pr['R_source']:.2f}) · standing {pr['standing_index']:.2f}")
        ax[r, 2].set(xlabel='A-P (um from nerve ring)', ylabel='phase (rad)', title=title)
        ax[r, 2].title.set_fontsize(7.5)
        ax[r, 3].plot(d.t_s, np.abs(cp.temporal[:, m]), lw=0.7)
        _mark_time(ax[r, 3], d)
        ax[r, 3].set_title(f"envelope · f={pr['freq_hz']:.3f} Hz · {pr['direction']} · "
                           f"{100 * cp.extras['eig_frac_band'][m]:.0f}% of band variance", fontsize=9)
    fig.tight_layout()
    return fig


# ======================================================================== parcels
def fig_parcels(d, par, sweep: dict = None):
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.4])
    K = par.k
    rng = np.random.default_rng(0)
    cmap = ListedColormap(rng.uniform(0.15, 1, (K, 3)))
    lab = par.extras['labels'].astype(float)
    for j, axis in enumerate((0, 1)):
        a = fig.add_subplot(gs[0, j])
        vol = d.to_volume(lab)
        with np.errstate(all='ignore'):
            img = np.nanmax(vol, axis=axis)
        a.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=0, vmax=K - 1, interpolation='nearest')
        a.set_title(f'{K} parcels ({"top" if axis == 0 else "side"})', fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    a = fig.add_subplot(gs[0, 2])
    if sweep:
        a.plot(sweep['ks'], sweep['loo_r2'], 'o-', label='held-out LOO R²')
        a2 = a.twinx()
        if 'split_half_ari' in sweep:
            a2.plot(sweep['ks'], sweep['split_half_ari'], 's--', color='tab:orange', label='split-half ARI')
            a2.axhline(sweep.get('min_ari', 0.5), color='tab:orange', lw=0.6, ls=':')
            a2.set_ylabel('split-half ARI', color='tab:orange')
        a.axvline(sweep['best_k'], color='firebrick', lw=0.8)
        a.set_xscale('log')
        a.set(xlabel='K', ylabel='LOO R²', title='K = finest reproducible parcellation')
    a = fig.add_subplot(gs[1, :2])
    X = par.extras['traces_dRR0']
    Z = (X - np.nanmean(X, 0)) / np.maximum(np.nanstd(X, 0), 1e-9)
    lo, hi = np.nanpercentile(Z, [2, 98])
    a.imshow(Z.T, aspect='auto', cmap=DIV, vmin=-max(abs(lo), hi), vmax=max(abs(lo), hi),
             extent=[d.t_s[0], d.t_s[-1], K, 0], interpolation='nearest')
    if d.encounter_frame is not None:
        a.axvline(d.t_s[d.encounter_frame], color='k')
    a.set(xlabel='time (s)', ylabel='parcel (anterior → posterior)', title='parcel traces (z-scored)')
    a = fig.add_subplot(gs[1, 2])
    with np.errstate(all='ignore'):
        C = np.corrcoef(np.nan_to_num(X[d.fit_rows]).T)
    a.imshow(C, cmap=DIV, vmin=-1, vmax=1)
    a.set(title='parcel correlation (A→P order)')
    fig.tight_layout()
    return fig


def fig_lag_distance(ld: dict, onset=None, onset_fit=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    if len(ld.get('lag_s', [])):
        ax[0].scatter(ld['dist_um'], ld['lag_s'], s=4, c=ld['r'], cmap='viridis', alpha=0.6)
        if 'wave_slope_s_per_um' in ld:
            x = np.linspace(0, ld['dist_um'].max(), 50)
            ax[0].plot(x, ld['wave_slope_s_per_um'] * x, 'r-',
                       label=f"wave: v={ld['wave_speed_um_s']:.1f} um/s, R²={ld['wave_r2']:.2f}")
            ax[0].plot(x, ld['diff_coef_s_per_um2'] * x ** 2, 'b--',
                       label=f"diffusion: D={ld['apparent_D_um2_s']:.0f} um²/s, R²={ld['diff_r2']:.2f}")
            ax[0].legend(fontsize=8)
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set(xlabel='A-P separation (um)', ylabel='lag (s; >0 posterior later)', title='parcel lag vs distance (post-encounter)')
    if onset is not None and len(onset):
        ax[1].scatter(onset['dist_um'], onset['onset_s'] - onset['onset_s'].min(), s=12, c=onset['rise'], cmap='magma')
        if onset_fit:
            ax[1].set_title(f"encounter onset spread: wave R²={onset_fit['wave_r2']:.2f} "
                            f"(v={onset_fit['wave_speed_um_s']:.1f} um/s), diffusion R²={onset_fit['diff_r2']:.2f} "
                            f"(D={onset_fit['apparent_D_um2_s']:.0f} um²/s)", fontsize=8)
        ax[1].set(xlabel='distance from earliest parcel (um)', ylabel='onset delay (s)')
    else:
        ax[1].axis('off')
    fig.tight_layout()
    return fig


def fig_roi_profiles(profiles: dict):
    """Heatmaps of ROI loading profiles for several methods."""
    n = len(profiles)
    fig, ax = plt.subplots(1, n, figsize=(4.5 * n, 0.3 * max(len(p) for p in profiles.values()) + 2), squeeze=False)
    for a, (name, P) in zip(ax[0], profiles.items()):
        a.imshow(P.to_numpy(), cmap=DIV, vmin=-1, vmax=1, aspect='auto')
        a.set_xticks(range(P.shape[1]), [c[:12] for c in P.columns], rotation=45, ha='right', fontsize=7)
        a.set_yticks(range(P.shape[0]), P.index, fontsize=7)
        a.set_title(f'{name}: ROI loading')
    fig.tight_layout()
    return fig
