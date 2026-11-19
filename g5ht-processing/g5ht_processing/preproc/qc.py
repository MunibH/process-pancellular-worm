"""QC figures, PASS/WARN report, summary.json and a self-contained HTML report (stage B).

Works on the in-memory stage-B result or on a loaded ``Preprocessed`` (same attribute names)::

    python -m g5ht_processing.preproc.qc /path/to/worm.nd2      # regenerate QC for an existing output
"""
from __future__ import annotations

import base64
import html
import io as _io
import os
import sys
import warnings
from datetime import datetime

import matplotlib

if 'matplotlib.pyplot' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from . import io  # noqa: E402
from .params import EXCL, FRAME_BAD  # noqa: E402
from .voxels import primary_reason  # noqa: E402

REASON_COLORS = ['#000000', '#3a3a3a', '#6b6b6b', '#e6194b', '#f58231', '#ffe119', '#911eb4',
                 '#4363d8', '#42d4f4', '#f032e6', '#bfef45', '#469990', '#9a6324', '#800000', '#808000']


def _quiet():
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter('ignore')
    return w


def _shade_bad(ax, t, frame_ok, color='crimson', alpha=0.15):
    bad = ~np.asarray(frame_ok, bool)
    if not bad.any():
        return
    d = np.diff(np.r_[0, bad.astype(int), 0])
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.axvspan(t[s], t[min(e, len(t) - 1)], color=color, alpha=alpha, lw=0)


def _mark_encounter(ax, r, t):
    enc = r.meta.get('encounter', {})
    if enc.get('frame') is not None:
        ax.axvline(t[int(enc['frame'])], color='k', lw=1.2, label=f"encounter ({enc['source']})")
    win = (r.meta.get('baseline') or {}).get('window')
    if win:
        ax.axvspan(t[win[0]], t[min(win[1], len(t) - 1)], color='tab:green', alpha=0.12,
                   label='baseline window')


def population_traces(r):
    """Mean dRR0_filtered over valid voxels (primary and percentile baselines) -> (T,), (T,)."""
    w = _quiet()
    try:
        v = r.valid_mask
        X = r.dRR0_filtered[:, v]
        prim = np.nanmean(X, axis=1)
        scale = (r.R0_pre / r.R0_pct)[v] if r.meta['baseline']['source'] == 'pre_encounter' else 1.0
        pct = np.nanmean((X + 1) * scale - 1, axis=1)
    finally:
        w.__exit__(None, None, None)
    return prim, pct


def detrended_population(r, window_s: float = 90.0, pct: float = 20.0):
    """Population trace minus its running-percentile trend (the slow-detrended variant dimred
    uses for fast, behaviour-locked dynamics) -> (detrended (T,), trend (T,))."""
    from .temporal import detrend_slow
    prim, _ = population_traces(r)
    ok = np.where(np.asarray(r.frame_ok, bool), prim, np.nan).astype(np.float32)
    return detrend_slow(ok, float(r.fps), window_s, pct)


# ------------------------------------------------------------------------- figures
def fig_frames(r):
    t = r.t_s
    fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True,
                           gridspec_kw={'height_ratios': [2, 1, 1, 0.6]})
    im = ax[0].imshow(r.zncc_tz.T, aspect='auto', cmap='viridis', vmin=np.nanpercentile(r.zncc_tz, 2),
                      vmax=1, extent=[t[0], t[-1], r.zncc_tz.shape[1] - 0.5, -0.5], interpolation='nearest')
    zz, tt = np.nonzero(r.bad_tz.T)
    ax[0].scatter(t[tt], zz, s=3, c='red', label='bad (t,z)')
    ax[0].set_ylabel('z plane')
    ax[0].set_title('RFP ZNCC vs temporal reference (red = flagged slice)')
    fig.colorbar(im, ax=ax[0], fraction=0.02)
    for name, y, c, fit in (('RFP', r.global_rfp, 'tab:red', r.bleach_rfp),
                            ('GFP', r.global_gfp, 'tab:green', r.bleach_gfp)):
        a = ax[1] if name == 'RFP' else ax[2]
        a.plot(t, y, c=c, lw=0.8, label=f'global {name} (tissue median)')
        lvl = np.nanmedian(y[:max(5, len(y) // 20)])
        a.plot(t, fit * lvl, 'k--', lw=1, label='bleach fit')
        _shade_bad(a, t, r.frame_ok)
        a.legend(fontsize=8, loc='upper right')
        a.set_ylabel('counts')
    reason = r.bad_reason_t
    for i, (k, b) in enumerate(FRAME_BAD.items()):
        sel = (reason & b) > 0
        ax[3].scatter(t[sel], np.full(sel.sum(), i), s=6, label=k)
    ax[3].set_yticks(range(len(FRAME_BAD)), list(FRAME_BAD))
    ax[3].set_xlabel('time (s)')
    ax[3].set_title(f'bad frames: {int((~r.frame_ok).sum())}/{len(t)}', fontsize=9)
    fig.tight_layout()
    return fig


def fig_mask(r, n_z=6):
    Z = r.valid_mask.shape[0]
    zs = np.unique(np.linspace(0, Z - 1, min(n_z, Z)).astype(int))
    prim = primary_reason(r.exclude_reason)
    cmap = ListedColormap(['#ffffff00'] + REASON_COLORS[1:len(EXCL) + 1])
    fig, ax = plt.subplots(3, len(zs), figsize=(3.2 * len(zs), 7.5), squeeze=False)
    ref = r.rfp_ref_native
    with np.errstate(all='ignore'):
        vmin, vmax = np.nanpercentile(ref, [2, 99.5])
    for j, z in enumerate(zs):
        ax[0, j].imshow(ref[z], cmap='gray', vmin=vmin, vmax=vmax)
        ax[0, j].contour(r.valid_mask_native[z], levels=[0.5], colors='lime', linewidths=0.6)
        ax[0, j].set_title(f'RFP + valid, z={z}', fontsize=8)
        ax[1, j].imshow(np.where(r.tissue_frac[z] > 0, prim[z], 0), cmap=cmap, vmin=0, vmax=len(EXCL),
                        interpolation='nearest')
        ax[1, j].set_title('exclusion reason (white = valid)', fontsize=8)
        with np.errstate(all='ignore'):
            ax[2, j].imshow(np.where(r.valid_mask[z], r.expected_noise[z], np.nan), cmap='magma')
        ax[2, j].set_title('expected dR/R noise (valid)', fontsize=8)
        for a in ax[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=REASON_COLORS[i + 1]) for i in range(len(EXCL))]
    fig.legend(handles, list(EXCL), loc='lower center', ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_noise(r):
    d = (r.meta.get('diag') or {})
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, ch, key in ((ax[0], 'RFP', 'noise_rfp'), (ax[1], 'GFP', 'noise_gfp')):
        pts = d.get(key)
        coef = r.meta['noise_model'][ch.lower()]
        if pts is not None and len(pts['x']):
            a.plot(pts['x'], pts['y'], 'o', ms=4, label='binned median var')
            x = np.linspace(0, np.max(pts['x']) * 1.05, 100)
            a.plot(x, coef[0] + coef[1] * x, 'k-', label=f'var = {coef[0]:.2f} + {coef[1]:.3f} F')
        a.set_xlabel(f'{ch} level (bg-subtracted counts)')
        a.set_ylabel('per-sample variance')
        a.set_title(f'{ch} noise model')
        a.legend(fontsize=8)
    v = r.valid_mask
    tis = r.tissue_frac >= r.meta['params']['min_tissue_frac']
    with np.errstate(all='ignore'):
        ax[2].hist(np.clip(r.expected_noise[tis], 0, 2), 60, alpha=0.5, label='tissue')
        ax[2].hist(np.clip(r.expected_noise[v], 0, 2), 60, alpha=0.7, label='valid')
    ax[2].axvline(r.meta['params']['max_rel_noise'], color='r', ls='--', label='max_rel_noise')
    ax[2].set_xlabel('expected per-sample dR/R noise')
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_population(r, behavior=None):
    t = r.t_s
    prim, pct = population_traces(r)
    rows = 3 if behavior is not None else 2
    fig, ax = plt.subplots(rows, 1, figsize=(13, 2.6 * rows + 1), sharex=True)
    ax[0].plot(t, prim, lw=1, label=f"dR/R0 ({r.meta['baseline']['source']} baseline)")
    if r.meta['baseline']['source'] == 'pre_encounter':
        ax[0].plot(t, pct, lw=1, alpha=0.7, label='dR/R0 (percentile baseline)')
    _mark_encounter(ax[0], r, t)
    _shade_bad(ax[0], t, r.frame_ok)
    try:
        det, trend = detrended_population(r)
        ax[0].plot(t, trend, lw=1, c='k', ls=':', label='running 20th pct (90 s)')
        ax[1].plot(t, det, lw=0.8, c='tab:green', label='dR/R0 minus running percentile (fast dynamics)')
    except Exception as e:  # noqa: BLE001
        print(f'[qc] detrended population failed: {type(e).__name__}: {e}')
    ax[0].set_ylabel('mean dR/R0 (valid voxels)')
    ax[0].legend(fontsize=8, loc='upper left')
    ax[1].plot(t, r.global_signal, lw=0.8, c='tab:purple', label='global corrected signal (normalized)')
    _mark_encounter(ax[1], r, t)
    ax[1].legend(fontsize=8, loc='upper left')
    if behavior is not None:
        sig = getattr(r, 'enc_signals', None) or {}
        for name, c in (('pumping', 'tab:orange'), ('speed', 'tab:blue')):
            y = sig.get(name)
            if y is not None:
                yy = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-9)
                ax[2].plot(t[:len(yy)], yy, lw=0.8, c=c, label=f'{name} (z)')
        _mark_encounter(ax[2], r, t)
        ax[2].legend(fontsize=8, loc='upper left')
    ax[-1].set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_encounter(r):
    sug = r.meta.get('encounter_suggestion') or {}
    sig = getattr(r, 'enc_signals', None) or {'global_signal': r.global_signal}
    sig = {k: v for k, v in sig.items() if v is not None}
    t = r.t_s
    fig, ax = plt.subplots(max(1, len(sig)), 1, figsize=(13, 2.2 * max(1, len(sig)) + 0.6), sharex=True,
                           squeeze=False)
    for a, (name, y) in zip(ax[:, 0], sig.items()):
        a.plot(t[:len(y)], y, lw=0.8)
        est = (sug.get('estimates') or {}).get(name)
        if est:
            a.axvline(t[est['frame']], color='tab:orange', ls='--',
                      label=f"changepoint {est['frame']} (d={est['effect']})")
        _mark_encounter(a, r, t)
        a.set_ylabel(name)
        a.legend(fontsize=8, loc='upper left')
    enc = r.meta['encounter']
    ax[0, 0].set_title(f"encounter used: {enc['frame']} ({enc['source']}) | data-inferred suggestion: "
                       f"{sug.get('frame')} (confidence {sug.get('confidence')}, "
                       f"{'confident' if sug.get('confident') else 'not confident'})", fontsize=10)
    ax[-1, 0].set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_voxel_maps(r):
    v = r.valid_mask
    pre = r.meta['baseline']['source'] == 'pre_encounter'
    maps = {'R0 (primary, baseline GFP/RFP)': r.R0_pre if pre else r.R0_pct}
    has = getattr(r, 'has', lambda k: hasattr(r, k))
    if has('R0_pre_voxel') and (r.meta.get('baseline') or {}).get('space') == 'local':
        maps['R0 per voxel (before regional smoothing)'] = r.R0_pre_voxel if pre else r.R0_pct_voxel
    if has('coherence_map'):
        maps['local coherence (r with ring neighbours)'] = r.coherence_map
    maps.update({'SNR (low-passed / residual variance)': r.snr_map, 'weight (1/noise^2)': r.weight,
                 'finite fraction': r.finite_frac, 'bad-sample fraction (RFP flags)': r.bad_sample_frac,
                 'RFP excess noise': r.rfp_excess})
    if has('patch_bad_frac'):
        maps['patch-flagged fraction (local misregistration)'] = r.patch_bad_frac
    if has('nuisance_var_frac') and r.meta['params'].get('correction') == 'regress_local':
        maps['nuisance variance fraction (regress_local)'] = r.nuisance_var_frac
    if r.meta['params']['correction'] == 'regress':
        maps['motion beta'] = r.beta_motion
    fig, ax = plt.subplots(len(maps), 1, figsize=(11, 2.4 * len(maps)))
    for a, (name, m) in zip(np.atleast_1d(ax), maps.items()):
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mm = np.nanmean(np.where(v, m, np.nan), axis=0)       # mean over z
            lo, hi = np.nanpercentile(mm, [2, 98]) if np.isfinite(mm).any() else (0, 1)
        im = a.imshow(mm, cmap='viridis', vmin=lo, vmax=hi, interpolation='nearest')
        a.set_title(f'{name} (mean over z, valid voxels)', fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.02)
    fig.tight_layout()
    return fig


def fig_traces(r, n=8, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.argwhere(r.valid_mask)
    t = r.t_s
    fig, ax = plt.subplots(n, 1, figsize=(13, 1.5 * n), sharex=True)
    if len(idx) == 0:
        return fig
    # stratify by expression: lowest to highest RFP
    rr = r.rfp_ref[tuple(idx.T)]
    order = np.argsort(rr)
    pick = order[np.linspace(0, len(order) - 1, n).astype(int)]
    for a, k in zip(ax, pick):
        z, y, x = idx[k]
        a.plot(t, r.dRR0[:, z, y, x], lw=0.5, c='0.6', label='dRR0')
        a.plot(t, r.dRR0_filtered[:, z, y, x], lw=1, c='tab:blue', label='dRR0_filtered')
        bs = np.asarray(r.bad_sample[:, z, y, x]) > 0
        if bs.any():
            a.plot(t[bs], np.zeros(bs.sum()), 'rx', ms=3, label='RFP-flagged')
        _shade_bad(a, t, r.frame_ok)
        _mark_encounter(a, r, t)
        a.set_ylabel(f'z{z} y{y} x{x}\nRFP {rr[k]:.0f}', fontsize=7)
    ax[0].legend(fontsize=7, ncol=4, loc='upper left')
    ax[-1].set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_kymograph(r):
    """5-HT kymograph (z-MIP of dR/R0, D-V mean) over the body-angle kymograph from the NIR spline
    (anterior at the top of both), with head curvature and registration quality below: posture-locked
    stripes in the signal are visible as matching structure in the angle panel."""
    t = r.t_s
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if getattr(r, 'has', lambda k: getattr(r, k, None) is not None)('kymo_ap_t'):
            kymo = np.asarray(r.kymo_ap_t, float)   # (T, W) mean over valid voxels per A-P column
            ylabel = 'kymograph: mean dRR0_filtered over valid voxels per A-P column'
        else:
            kymo = np.nanmean(r.zmip, axis=1)       # older outputs: z-MIP (biased up on noisy data)
            ylabel = 'kymograph: z-MIP of dRR0_filtered, mean over D-V'
        lo, hi = np.nanpercentile(kymo, [2, 98]) if np.isfinite(kymo).any() else (0, 1)
    ang = getattr(r, 'beh_posture_angles', None)
    has_ang = ang is not None and np.ndim(ang) == 2
    fig, axes = plt.subplots(3 if has_ang else 2, 1, figsize=(13, 9 if has_ang else 5.5), sharex=True,
                             gridspec_kw={'height_ratios': [3, 2.2, 1.2] if has_ang else [3, 1.2]})
    ax = axes[0]
    im = ax.imshow(kymo.T, aspect='auto', cmap='magma', vmin=lo, vmax=hi,
                   extent=[t[0], t[-1], kymo.shape[1], 0], interpolation='nearest')
    _mark_encounter(ax, r, t)
    ax.set_ylabel('A-P position (binned px)')
    pc = (r.meta.get('posture_coupling') or {}).get('all') or {}
    ax.set_title(ylabel +
                 (f"   |   posture coupling (median max-|r| per bin): {pc.get('median', float('nan')):.2f} "
                  f"(null {pc.get('null_median', float('nan')):.2f})" if pc else ''))
    fig.colorbar(im, ax=ax, fraction=0.02, label='dR/R0')
    if has_ang:
        a = np.asarray(ang, float)
        with np.errstate(all='ignore'):
            a = a - np.nanmean(a, axis=1, keepdims=True)
        lim = float(np.nanpercentile(np.abs(a), 98)) if np.isfinite(a).any() else 1.0
        im2 = axes[1].imshow(a.T, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim,
                             extent=[t[0], t[-1], a.shape[1], 0], interpolation='nearest')
        _mark_encounter(axes[1], r, t)
        axes[1].set_ylabel('spline segment (head → tail)')
        axes[1].set_title('body angle along the spline (NIR), per volume', fontsize=10)
        fig.colorbar(im2, ax=axes[1], fraction=0.02, label='angle − mean (rad)')
    axb = axes[-1]
    z = np.asarray(getattr(r, 'zncc_patch_mean_t', np.full(len(t), np.nan)), float)
    if not np.isfinite(z).any():
        z = np.nanmean(np.asarray(r.zncc_tz, float), 1)
    axb.plot(t, z, lw=0.8, color='tab:green', label='mean patch ZNCC')
    hc = getattr(r, 'beh_posture_head_curv', None)
    if hc is not None:
        ax2 = axb.twinx()
        ax2.plot(t[:len(hc)], np.abs(np.asarray(hc, float)), lw=0.6, color='tab:purple', alpha=0.7, label='|head curvature| (rad)')
        ax2.set_yticks([])
        ax2.legend(fontsize=7, loc='upper right')
    _mark_encounter(axb, r, t)
    axb.legend(fontsize=7, loc='lower left')
    axb.set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_rfp_modes(r):
    """Temporal modes of the whole-worm RFP (the shared registration / defocus artifact used as nuisance
    regressors in 'regress_rfp_modes') and their per-voxel regression coefficients."""
    M = np.asarray(r.rfp_mode_t, float)
    L = np.asarray(r.rfp_mode_loading, float)          # (k, Z, H, W)
    k = M.shape[1]
    t = r.t_s
    fig = plt.figure(figsize=(14, 2.2 * k + 1))
    gs = fig.add_gridspec(k, 2, width_ratios=[3, 2])
    v = r.valid_mask
    for i in range(k):
        a = fig.add_subplot(gs[i, 0])
        a.plot(t, M[:, i], lw=0.7)
        _mark_encounter(a, r, t)
        _shade_bad(a, t, r.frame_ok)
        a.set_ylabel(f'mode {i + 1}', fontsize=8)
        b = fig.add_subplot(gs[i, 1])
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mm = np.nanmean(np.where(v, L[i], np.nan), axis=0)
            lim = np.nanpercentile(np.abs(mm), 98) if np.isfinite(mm).any() else 1
        b.imshow(mm, cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
        b.set_xticks([]); b.set_yticks([])
        b.set_title(f'beta of mode {i + 1} (mean over z)', fontsize=8)
    fig.suptitle('RFP temporal modes (high-passed relative RFP, whole worm): shared artifact regressors', fontsize=10)
    fig.tight_layout()
    return fig


def fig_null_region(r):
    """Negative-control region (no release sites): its trace against registration quality and the
    nerve-ring / population signal, pre and post encounter."""
    t = r.t_s
    nr = (r.meta.get('null_region') or {})
    fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    x = np.asarray(r.null_region_t, float)
    pop, _ = population_traces(r)
    ax[0].plot(t, x, lw=1, color='tab:red', label=f"null region ({nr.get('null_roi', '?')} + anterior tissue), n={nr.get('n_valid')}")
    ax[0].plot(t, pop, lw=0.8, color='0.4', alpha=0.7, label='population mean dR/R0')
    _mark_encounter(ax[0], r, t)
    _shade_bad(ax[0], t, r.frame_ok)
    fl = nr.get('noise_floor') or {}
    ax[0].set_title(f"null region: pre std {fl.get('std_pre') or float('nan'):.3f} vs floor {fl.get('floor_pre') or float('nan'):.3f}; "
                    f"r(zncc) pre {fl.get('r_zncc_pre') or float('nan'):+.2f}, post {fl.get('r_zncc_post') or float('nan'):+.2f}", fontsize=10)
    ax[0].set_ylabel('dR/R0')
    ax[0].legend(fontsize=8, loc='upper left')
    z = np.asarray(getattr(r, 'zncc_patch_mean_t', np.full(len(t), np.nan)), float)
    if not np.isfinite(z).any():
        z = np.nanmean(np.asarray(r.zncc_tz, float), 1)
    ax[1].plot(t, z, lw=0.8, color='tab:green', label='mean patch ZNCC (registration quality)')
    ax[1].plot(t, r.global_rfp / np.nanmedian(r.global_rfp) * np.nanmedian(z), lw=0.6, color='tab:red', alpha=0.6, label='global RFP (scaled)')
    _mark_encounter(ax[1], r, t)
    ax[1].legend(fontsize=8, loc='lower left')
    sc = r.meta.get('scatter_test') or {}
    ax[2].axis('off')
    txt = [f"scatter test (post - pre GFP): annulus {sc.get('annulus_dGFP')!s:.6} counts vs inside null region {sc.get('null_region_dGFP')!s:.6} counts "
           f"(ratio {sc.get('ratio_annulus_over_tissue')!s:.5})" if sc.get('annulus_dGFP') is not None else f"scatter test: {sc.get('reason')}",
           'A ratio near 1 means the null region rises with the off-worm haze (optical spread); near 0 means tissue-specific.',
           f"noise floor = sqrt(mean sigma_in-band^2 / n_eff), n_eff = {fl.get('n_eff')} (independent-noise approximation)"]
    ax[2].text(0, 0.9, '\n'.join(txt), va='top', fontsize=9)
    ax[-1].set_xlabel('time (s)')
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------- checks / report
def qc_checks(r) -> list:
    m = r.meta
    out = []

    def add(ok, msg, warn='WARN'):
        out.append(('PASS' if ok else warn, msg))

    pv = m['mask']['pct_valid_of_tissue']
    add(pv >= 40, f'{pv:.1f}% of tissue voxels valid ({m["mask"]["n_valid_voxels"]} voxels)')
    nb, T = m['frames']['n_bad'], len(r.t_s)
    add(nb <= 0.1 * T, f'{nb}/{T} bad frames ({100 * nb / T:.1f}%)')
    enc = m['encounter']
    control = (m.get('baseline') or {}).get('dataset_kind') == 'gfp_control'
    if control:
        out.append(('INFO', f"GFP control (no sensor): baseline = {m['baseline']['source']} (percentile {m['baseline'].get('percentile')}, "
                            f"{m['baseline'].get('space')}); encounter ignored"))
        try:
            prim, _ = population_traces(r)
            q1, q50, q99 = np.nanpercentile(prim[np.asarray(r.frame_ok, bool)], [1, 50, 99])
            add(abs(q50) < 0.05 and abs(q1) < 0.3 and abs(q99) < 0.3,
                f'control population dR/R0: median {q50:+.3f}, 1st/99th pct {q1:+.2f}/{q99:+.2f} (must sit at 0)')
        except Exception as e:  # noqa: BLE001
            print(f'[qc] control check failed: {e}')
    else:
        add(enc['source'] == 'manual', f"encounter = {enc['frame']} (source: {enc['source']})")
    add(control or m['baseline']['source'] == 'pre_encounter',
        f"baseline = {m['baseline']['source']} {m['baseline'].get('window') or ''} {m['baseline'].get('reason', '')}")
    with np.errstate(all='ignore'):
        v = r.valid_mask
        fin = float(np.isfinite(r.dRR0_filtered[r.frame_ok][:, v]).mean()) if v.any() else 0.0
    add(fin >= 0.95, f'{100 * fin:.1f}% finite dRR0_filtered (valid voxels, good frames)')
    bl = m['bleach_fit']['rfp']
    if bl.get('ok'):
        out.append(('INFO', f"RFP bleaching {bl['loss_pct']:.0f}% over the recording (tau {bl['tau_s']:.0f}s)"))
    with np.errstate(all='ignore'):
        out.append(('INFO', f'median SNR (valid) = {np.nanmedian(r.snr_map[v]):.2f}; '
                            f'median local coherence = {np.nanmedian(r.coherence_map[v]):.2f}'
                    if getattr(r, 'has', lambda k: hasattr(r, k))('coherence_map') else
                    f'median SNR (valid) = {np.nanmedian(r.snr_map[v]):.2f}'))
    ex = m['mask']['excluded_by_reason']
    sig_ex = {k: ex.get(k, 0) for k in ('low_baseline', 'incoherent', 'low_snr')}
    out.append(('INFO', 'signal-based exclusions: ' + ', '.join(f'{k} {n}' for k, n in sig_ex.items())))
    # a few ill-conditioned voxels must not carry the variance (regional baseline guards this)
    try:
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            X = r.dRR0_filtered[r.frame_ok][:, v]
            var = np.nanvar(X, axis=0)
            var = var[np.isfinite(var)]
            if var.size > 1000:
                top = np.sort(var)[-max(1, var.size // 1000):].sum() / var.sum()
                add(top < 0.05, f'top 0.1% of voxels carry {100 * top:.1f}% of dR/R0 variance')
    except Exception as e:  # noqa: BLE001
        print(f'[qc] variance-share check failed: {type(e).__name__}: {e}')
    nf = m['frames'].get('n_invalid_frac')
    if nf:
        out.append(('INFO', f'{nf} frames dropped for > {100 * m["params"].get("max_invalid_frac_t", 0.35):.0f}% invalid samples'))
    st = int(((np.asarray(r.bad_reason_t) & FRAME_BAD.get('startup', 0)) > 0).sum())
    if st:
        out.append(('INFO', f'{st} startup frames dropped (first {m["params"].get("skip_start_s", 0):g} s + early outliers)'))
    pb = m.get('patches') or {}
    if pb.get('n'):
        with np.errstate(all='ignore'):
            out.append(('INFO', f"local registration QC: {pb['n']} patches, floor {pb.get('floor')}; "
                                f"median patch-flagged fraction (valid) = {np.nanmedian(r.patch_bad_frac[v]):.3f}"))
    nr = m.get('null_region') or {}
    fl = nr.get('noise_floor') or {}
    if nr.get('reason') == 'ok' and fl.get('std_pre') is not None and fl.get('floor_pre'):
        ok_std = fl['std_pre'] <= 1.5 * fl['floor_pre']
        ok_r = fl.get('r_zncc_pre') is None or abs(fl['r_zncc_pre']) < 0.3
        add(ok_std and ok_r, f"null region ({nr.get('null_roi')}) pre-encounter: std {fl['std_pre']:.3f} vs noise floor "
                             f"{fl['floor_pre']:.3f} (x{fl['std_pre'] / fl['floor_pre']:.1f}); r(zncc) = {fl.get('r_zncc_pre') or float('nan'):+.2f}"
                             + (f"; {100 * nr['patch_flag_frac_pre']:.0f}% of its pre-encounter samples patch-flagged"
                                if nr.get('patch_flag_frac_pre') is not None else ''))
    else:
        out.append(('WARN', f"null region check skipped: {nr.get('reason')}"))
    pcp = (m.get('posture_coupling') or {})
    if pcp.get('all'):
        a_ = pcp['all']
        msg = f"posture coupling of the A-P pattern: median max-|r| {a_['median']:.2f} (null {a_['null_median']:.2f}), " \
              f"90th pct {a_['p90']:.2f}; variance explained by posture (held-out) {100 * (a_.get('frac_variance') or 0):.0f}%"
        for w in ('pre', 'post'):
            if pcp.get(w):
                msg += f"; {w} {pcp[w]['median']:.2f}"
        out.append(('INFO', msg))
    rm = m.get('rfp_modes')
    if rm:
        out.append(('INFO', f"regress_rfp_modes: {rm['k']} RFP temporal modes regressed out per voxel"))
    sc = m.get('scatter_test') or {}
    if sc.get('ratio_annulus_over_tissue') is not None:
        out.append(('INFO', f"scatter test: post-pre GFP change in the off-worm annulus is {sc['ratio_annulus_over_tissue']:.2f}x "
                            f"the change inside the null region ({sc['annulus_dGFP']:.2f} vs {sc['null_region_dGFP']:.2f} counts)"))
    for w in enc.get('warnings', []):
        out.append(('WARN', w))
    try:
        from .annotations import all_encounter_labels
        labels = all_encounter_labels(r.out_dir)
        if len(set(labels.values())) > 1:
            out.append(('WARN', 'encounter labels disagree: ' + ', '.join(f'{k}={v}' for k, v in labels.items()) +
                        f"; output uses {enc['frame']} ({enc['source']})"))
    except Exception as e:  # noqa: BLE001
        print(f'[qc] encounter-label check failed: {type(e).__name__}: {e}')
    return out


def summary_dict(r) -> dict:
    m = r.meta
    prim, _ = population_traces(r)
    return {
        'schema_version': m['schema_version'], 'created_at': m['created_at'],
        'shape_tzhw': m['shape_tzhw'], 'fps': m['fps'],
        'n_valid_voxels': m['mask']['n_valid_voxels'], 'pct_valid_of_tissue': m['mask']['pct_valid_of_tissue'],
        'excluded_by_reason': m['mask']['excluded_by_reason'],
        'n_bad_frames': m['frames']['n_bad'], 'n_manual_bad_frames': m['frames']['n_manual'],
        'bad_zplanes': m['frames']['bad_z'],
        'encounter': m['encounter'], 'encounter_suggestion': m['encounter_suggestion'],
        'baseline': m['baseline'], 'correction': m['params']['correction'], 'bleach': m['params']['bleach'],
        'noise_model': m['noise_model'], 'null_region': m.get('null_region'), 'scatter_test': m.get('scatter_test'),
        'patches': m.get('patches'), 'posture_coupling': m.get('posture_coupling'), 'rfp_modes': m.get('rfp_modes'),
        'dataset_kind': (m.get('baseline') or {}).get('dataset_kind'),
        'population_dRR0_range': [float(np.nanpercentile(prim, 1)), float(np.nanpercentile(prim, 99))]
        if np.isfinite(prim).any() else None,
        'qc': [f'[{s}] {msg}' for s, msg in qc_checks(r)],
        'runtime_s': m.get('runtime_s'),
    }


def _png(fig, path, dpi=110) -> str:
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    buf = _io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


FIGURES = [
    ('population', 'Population signal', 'Mean dR/R0 over valid voxels with the encounter, baseline window and bad frames (red).'),
    ('encounter', 'Encounter', 'Per-signal changepoints used to suggest the encounter frame.'),
    ('frames', 'Frames', 'Registration QC per (frame, z) and global intensity/bleaching.'),
    ('mask', 'Voxel mask', 'Valid voxels on the RFP reference, exclusion reasons and expected noise.'),
    ('noise', 'Noise model', 'Expression-dependent noise fit (var = a + b F) and the noise floor.'),
    ('voxel_maps', 'Voxel QC maps', 'Per-voxel maps (z-averaged).'),
    ('traces', 'Example voxels', 'Voxels spanning low to high expression; grey = unfiltered, blue = analysis-ready.'),
    ('kymograph', 'Kymograph and posture', 'Space-time view of the analysis-ready signal over the body-angle kymograph '
                                           'from the NIR spline; stripes shared by both are posture-locked.'),
    ('rfp_modes', 'RFP artifact modes', 'Temporal modes of the static RFP channel regressed out of every voxel '
                                        '(regress_rfp_modes) and their coefficient maps.'),
    ('null_region', 'Negative-control region', 'Anterior of the metacorpus there are no release sites: its dR/R0 must sit at the '
                                               'noise floor before the encounter and must not track registration quality.'),
]


def make_report(r, out_dir: str, behavior=None) -> str:
    """Write all figures, qc_report.txt, summary.json and report.html into preprocess/qc/."""
    d = io.qc_dir(out_dir)
    makers = {'population': lambda: fig_population(r, behavior), 'encounter': lambda: fig_encounter(r),
              'frames': lambda: fig_frames(r), 'mask': lambda: fig_mask(r), 'noise': lambda: fig_noise(r),
              'voxel_maps': lambda: fig_voxel_maps(r), 'traces': lambda: fig_traces(r),
              'kymograph': lambda: fig_kymograph(r), 'null_region': lambda: fig_null_region(r),
              'rfp_modes': lambda: fig_rfp_modes(r)}
    imgs = {}
    has = getattr(r, 'has', lambda k: getattr(r, k, None) is not None)
    for key, _, _ in FIGURES:
        if key == 'rfp_modes' and not has('rfp_mode_t'):
            continue
        try:
            imgs[key] = _png(makers[key](), os.path.join(d, f'{key}.png'))
        except Exception as e:  # noqa: BLE001
            print(f'[qc] figure {key} failed: {type(e).__name__}: {e}')
    checks = qc_checks(r)
    with open(os.path.join(d, 'qc_report.txt'), 'w') as f:
        f.write('\n'.join(f'[{s}] {m}' for s, m in checks) + '\n')
    summ = summary_dict(r)
    io.write_json(os.path.join(d, 'summary.json'), summ)
    path = os.path.join(d, 'report.html')
    with open(path, 'w') as f:
        f.write(_html(r, out_dir, checks, imgs))
    print(f'[qc] report -> {path}')
    return path


def _html(r, out_dir, checks, imgs) -> str:
    m = r.meta
    name = os.path.basename(out_dir.rstrip('/'))
    color = {'PASS': '#1a7f37', 'WARN': '#b35900', 'INFO': '#555'}
    rows = ''.join(f'<li><b style="color:{color.get(s, "#000")}">{s}</b> {html.escape(msg)}</li>'
                   for s, msg in checks)
    params = m['params']
    from .params import PreprocParams
    diff = PreprocParams.from_dict(params).diff()
    ptable = ''.join(f'<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>'
                     for k, v in sorted(params.items()))
    reasons = ''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k, v in m['mask']['excluded_by_reason'].items())
    figs = ''.join(f'<section><h2>{t}</h2><p class="cap">{c}</p>'
                   f'<img src="data:image/png;base64,{imgs[k]}"/></section>'
                   for k, t, c in FIGURES if k in imgs)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Preprocessing QC</title>
<style>
:root {{ --bg:#fff; --fg:#1b1b1b; --muted:#666; --card:#f6f6f4; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16171a; --fg:#e8e8e8; --muted:#a0a0a0; --card:#202226; }}
  img {{ background:#fff; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,sans-serif; margin:0 auto;
       max-width:1200px; padding:16px; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:16px; margin:24px 0 4px; }}
.cap,.muted {{ color:var(--muted); margin:0 0 6px; }} img {{ max-width:100%; border-radius:6px; }}
.card {{ background:var(--card); border-radius:8px; padding:10px 14px; margin:10px 0; }}
table {{ border-collapse:collapse; font-size:12px; }} td {{ padding:2px 10px 2px 0; vertical-align:top; }}
details {{ margin:6px 0; }} ul {{ margin:4px 0; padding-left:18px; }}
</style></head><body>
<h1>{html.escape(name)}</h1>
<p class="muted">preprocessed {m['created_at']} · git {m.get('git_rev')} · T×Z×H×W = {' × '.join(map(str, m['shape_tzhw']))}
 · {m['fps']:.3f} vol/s · correction <b>{params['correction']}</b> · bleach <b>{params['bleach']}</b></p>
<div class="card"><b>QC</b><ul>{rows}</ul></div>
<div class="card"><b>Non-default parameters:</b> {html.escape(str(diff) if diff else 'none')}
<details><summary>all parameters</summary><table>{ptable}</table></details>
<details><summary>voxels excluded by reason (within tissue)</summary><table>{reasons}</table></details></div>
{figs}
<p class="muted">Generated {datetime.now():%Y-%m-%d %H:%M} by g5ht_processing.preproc.qc</p>
</body></html>"""


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Regenerate QC figures/report for an existing preprocessed output.')
    ap.add_argument('target', help='nd2 path or dataset OUT_DIR')
    a = ap.parse_args()
    from .context import load_behavior_safe
    out_dir = io.out_dir_from(a.target)
    pp = io.load_preprocessed(out_dir)
    from .signal import attach_enc_signals
    beh = load_behavior_safe(out_dir)
    attach_enc_signals(pp, beh)
    make_report(pp, out_dir, behavior=beh)


if __name__ == '__main__':
    main()
