"""Figures of notebook 25: one recording in full, and the cohort at a glance.

One recording (``b`` = ``data.load(rec, cfg)``); every function returns the Figure:
    fig_space(b, cfg)          anatomy: max and mean projections along the three axes, RFP and GFP references
    fig_quality_maps(b, cfg)   where the usable voxels are: valid count, SNR, baseline
    fig_signal_maps(b, cfg)    signal maps before / after the encounter (mean and max over time) + snapshots in time
    fig_imaging(b, cfg)        imaging quality over time: channels, registration, bad volumes, coverage, null region
    fig_signal(b, cfg)         S and the A-P kymographs (voxel and photon-pooled)
    fig_behaviour(b, cfg)      every behaviour measure over the recording
    fig_tracking(b, cfg)       tracking and synchronisation quality over time
    fig_zoom(b, cfg, t0=None)  20 Hz close-ups: speed, v_posture, nose angle
    fig_coupling(b, cfg)       signal against movement
    PANELS                     {tab name: function}, the order used by the decision tool
Cohort:
    cohort_table(cfg)          one row per recording: numbers, automatic suggestion, your decision
    fig_contact(cfg, what)     small multiples of every recording: 'kymo' | 'zmip' | 'traces'

All time axes are seconds from the start of the recording. Dotted vertical line = encounter; grey shading = bad
volumes; green span (when a decision with a usable range is passed) = the usable range.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..common.style import GROUP_COLORS, savefig, set_style
from . import checks as CK
from . import data as QD
from .config import Config
from .data import AXES, BAD_BITS, KP_NAMES, Bundle

UM = 1.08                                    # µm per product voxel (all three axes)
C_ENC, C_BAD = 'k', '0.82'
DEC_COLOR = {'usable': '#1b7837', 'not usable': '#b2182b', 'unsure': '#b35806', 'undecided': '0.35'}


def _plt(cfg):
    import matplotlib.pyplot as plt
    set_style(cfg.style.preset, cfg.style.font)
    return plt


def _save(fig, name, b, cfg: Config):
    if cfg.style.save:
        savefig(fig, f'{b.rec.name}__{name}', QD.STUDY, formats=tuple(cfg.style.formats))
    return fig


def _nan(fn, a, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, *args, **kw)


def _stretch(img, gamma=0.6):
    a = np.asarray(img, float)
    if not np.isfinite(a).any():
        return np.zeros_like(a)
    lo, hi = np.nanpercentile(a, [1, 99.7])
    return np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1) ** gamma


def _lim(a, pct=99.0) -> float:
    v = np.abs(np.asarray(a, float))
    v = v[np.isfinite(v)]
    return float(np.percentile(v, pct)) if v.size and np.percentile(v, pct) > 0 else 1.0


def _smooth(x, n):
    import pandas as pd
    n = max(1, int(n))
    return pd.Series(np.asarray(x, float)).rolling(n, center=True, min_periods=max(1, n // 3)).mean().to_numpy()


def _runs(mask):
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(d[::2], d[1::2]))


def _time_axis(ax, b: Bundle, bad=True, decision=None):
    """Encounter line, bad-volume shading and the usable range on a time axis."""
    if bad:
        for a, e in _runs(~b.ok):
            ax.axvspan(b.t[a] - b.dt / 2, b.t[min(e, b.T) - 1] + b.dt / 2, color=C_BAD, lw=0, zorder=0)
    if b.t_enc is not None:
        ax.axvline(b.t_enc, color=C_ENC, lw=1.0, ls=':', zorder=5)
    if decision is not None and decision.t_range_s:
        t0, t1 = decision.t_range_s
        for a, e in ((b.t[0], t0), (t1, b.t[-1])):
            if e > a:
                ax.axvspan(a, e, color='#b2182b', alpha=0.10, lw=0, zorder=0)
    ax.set_xlim(b.t[0], b.t[-1])


def _trace(ax, b, y, color, label=None, smooth_s=0.0, lw=0.6, alpha=0.9, thick=True):
    y = np.asarray(y, float)
    if smooth_s and thick:
        ax.plot(b.t, y, color=color, lw=lw, alpha=0.35)
        ax.plot(b.t, _smooth(y, smooth_s / b.dt), color=color, lw=1.6, label=label)
    else:
        ax.plot(b.t, y, color=color, lw=max(lw, 0.9), alpha=alpha, label=label)


def _missing(ax, text):
    ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color='#b2182b', fontsize=9)
    ax.set_yticks([])


def _empty(plt, text):
    fig, ax = plt.subplots(figsize=(8, 1.6))
    ax.text(0.5, 0.5, text, ha='center', va='center')
    ax.set_axis_off()
    return fig


def _three_view(fig, cell, top, side, end, title='', labels=True, **kw):
    """Top view (A-P x D-V), side view below (A-P x depth), end view to the right (depth x D-V), sharing edges."""
    ny, nx = top.shape
    nz = side.shape[0]
    gs = cell.subgridspec(2, 2, width_ratios=[nx, nz], height_ratios=[ny, nz], wspace=0.03, hspace=0.05)
    a_top, a_end, a_side = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
    kw = {'aspect': 'auto', 'interpolation': 'nearest', **kw}
    im = a_top.imshow(top, extent=(0, nx * UM, ny * UM, 0), **kw)
    a_side.imshow(side, extent=(0, nx * UM, nz * UM, 0), **kw)
    a_end.imshow(end.T, extent=(0, nz * UM, ny * UM, 0), **kw)
    a_top.set_xticks([])
    a_end.set_yticks([])
    a_top.set_title(title, loc='left', fontsize=9)
    if labels:
        a_top.set_ylabel('D-V (µm)')
        a_side.set_ylabel('depth (µm)')
        a_side.set_xlabel('A-P (µm, anterior left)')
        a_end.set_xlabel('depth (µm)')
    else:
        for a in (a_top, a_side, a_end):
            a.tick_params(labelsize=7)
    return im, (a_top, a_side, a_end)


def _views(b, prefix):
    """(top, side, end) projections stored as <prefix>_z / _y / _x, or None."""
    if f'{prefix}_z' not in b:
        return None
    return tuple(b[f'{prefix}_{ax}'].astype(float) for ax in AXES)


# ----------------------------------------------------------------------------- space
def fig_space(b: Bundle, cfg: Config):
    """Anatomy of the time-median references. Each block shows three views of the head: from above (large), from
    the side (below) and from the front (right). Top row: brightest voxel along the line of sight (max);
    bottom row: average (mean). Left: RFP, right: GFP."""
    plt = _plt(cfg)
    fig = plt.figure(figsize=(cfg.style.width, 7.4))
    outer = fig.add_gridspec(2, 2, wspace=0.12, hspace=0.28, left=0.05, right=0.99, top=0.9, bottom=0.08)
    for j, (ch, name) in enumerate((('rfp', 'RFP reference'), ('gfp', 'GFP reference'))):
        for i, how in enumerate(('max', 'mean')):
            v = _views(b, f'{ch}_{how}')
            if v is None:
                _missing(fig.add_subplot(outer[i, j]), f'no {name} in the product')
                continue
            lo, hi = np.nanpercentile(np.concatenate([x.ravel() for x in v]), [1, 99.7])
            st = lambda x: np.clip((np.nan_to_num(x, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1) ** cfg.view.gamma   # noqa
            _three_view(fig, outer[i, j], *(st(x) for x in v), title=f'{name}: {how} projection',
                        cmap=cfg.style.cmap_anat, vmin=0, vmax=1)
    fig.suptitle(f'Anatomy  ·  {b.title()}', fontsize=11)
    return _save(fig, 'space', b, cfg)


def fig_quality_maps(b: Bundle, cfg: Config):
    """Where the usable signal is, in the same three views. Left: number of valid voxels along the line of sight
    (0 = nothing usable there). Middle: the largest signal-to-noise ratio along the line of sight. Right: mean
    baseline R0 of the valid voxels."""
    plt = _plt(cfg)
    fig = plt.figure(figsize=(cfg.style.width, 4.3))
    outer = fig.add_gridspec(1, 3, wspace=0.16, left=0.05, right=0.99, top=0.84, bottom=0.14)
    specs = (('valid_count', 'valid voxels along the line of sight (count)', 'viridis', None),
             ('snr_max', 'SNR, max along the line of sight', 'magma', 99.5),
             ('r0_mean', 'baseline R0 of valid voxels, mean', 'cividis', 99.5))
    for j, (key, title, cmap, pct) in enumerate(specs):
        v = _views(b, key)
        if v is None:
            _missing(fig.add_subplot(outer[0, j]), f'{key} not in the product')
            continue
        allv = np.concatenate([x.ravel() for x in v])
        fin = allv[np.isfinite(allv)]
        vmax = (fin.max() if pct is None else np.percentile(fin, pct)) if fin.size else 1.0
        im, axs = _three_view(fig, outer[0, j], *v, title=title, cmap=cmap, vmin=0, vmax=max(vmax, 1e-9))
        fig.colorbar(im, ax=axs, shrink=0.75, pad=0.02)
    cov, mask = b.prod('coverage'), b.prod('mask')
    fig.suptitle(f"Usable voxels  ·  {b.label}  ·  {mask.get('pct_valid_of_tissue', float('nan')):.0f} % of tissue "
                 f"voxels valid; valid A-P extent {100 * cov.get('pooled_ap_valid_frac', cov.get('ap_valid_frac', np.nan)):.0f} %",
                 fontsize=11)
    return _save(fig, 'quality_maps', b, cfg)


def fig_signal_maps(b: Bundle, cfg: Config):
    """The signal seen from above (brightest valid voxel along depth, ΔR/R0). Top: averaged over time before and
    after the encounter (mean), the largest value reached (max), and post − pre. Below: snapshots across the
    recording, each an average of a few volumes; the time of each is in its title (bold = after the encounter)."""
    plt = _plt(cfg)
    S = b['strip'].astype(float)
    n = len(S)
    ncol = 6
    nrow_s = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(cfg.style.width, 2.3 + 1.25 * nrow_s + 1.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.25 * nrow_s], hspace=0.22, left=0.04, right=0.93, top=0.92, bottom=0.04)
    top = gs[0].subgridspec(2, 3, wspace=0.05, hspace=0.25)
    ext = (0, S.shape[2] * UM, S.shape[1] * UM, 0)
    have = 'zmip_mean_pre' in b and 'zmip_mean_post' in b
    maps = {k: b[k].astype(float) for k in ('zmip_mean_pre', 'zmip_mean_post', 'zmip_max_pre', 'zmip_max_post') if k in b}
    v = _lim(np.concatenate([m.ravel() for k, m in maps.items() if 'mean' in k] + [S.ravel()]), cfg.style.pct)
    vx = _lim(np.concatenate([m.ravel() for k, m in maps.items() if 'max' in k] or [np.ones(1)]), cfg.style.pct)
    cells = [('zmip_mean_pre', 'mean, before the encounter', v), ('zmip_mean_post', 'mean, after the encounter', v),
             (None, 'mean: after − before', v), ('zmip_max_pre', 'max, before', vx), ('zmip_max_post', 'max, after', vx)]
    im = None
    for k, (key, title, lim) in enumerate(cells):
        ax = fig.add_subplot(top[k // 3, k % 3])
        ax.set_facecolor('0.85')
        if key is None:
            img = maps['zmip_mean_post'] - maps['zmip_mean_pre'] if have else None
        else:
            img = maps.get(key)
        if img is None:
            _missing(ax, 'needs an encounter label' if b.t_enc is None else 'too few volumes')
        else:
            im = ax.imshow(img, extent=ext, aspect='auto', cmap=cfg.style.cmap_signal, vmin=-lim, vmax=lim)
            ax.set_title(f'{title}  (colour ±{lim:.2g})', fontsize=9, loc='left')
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(top[1, 2])
    ax.set_axis_off()
    ax.text(0, 0.9, 'A-P horizontal (anterior left), D-V vertical.\nGrey = no valid voxel.\nMean maps and snapshots share '
            f'one colour scale (±{v:.2g});\nmax maps have their own.', va='top', fontsize=9, transform=ax.transAxes)
    strip = gs[1].subgridspec(nrow_s, ncol, wspace=0.04, hspace=0.3)
    for k in range(n):
        ax = fig.add_subplot(strip[k // ncol, k % ncol])
        ax.set_facecolor('0.85')
        im = ax.imshow(S[k], extent=ext, aspect='auto', cmap=cfg.style.cmap_signal, vmin=-v, vmax=v)
        t = float(b['strip_t'][k])
        after = b.t_enc is not None and t >= b.t_enc
        ax.set_title(f'{t:.0f} s', fontsize=8, fontweight='bold' if after else 'normal', pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    cax = fig.add_axes([0.945, 0.06, 0.012, 0.3])
    fig.colorbar(im, cax=cax, label='ΔR/R0')
    fig.suptitle(f'Signal maps  ·  {b.title()}', fontsize=11)
    return _save(fig, 'signal_maps', b, cfg)


# ----------------------------------------------------------------------------- time
def fig_imaging(b: Bundle, cfg: Config, decision=None):
    """Imaging quality over the whole recording. From the top: the two channels' overall brightness (each divided
    by its median); registration score of every plane (rows = depth) and its average
    per volume; why volumes were flagged bad; how much data is missing; the null region next to the global signal."""
    plt = _plt(cfg)
    fig, axs = plt.subplots(6, 1, figsize=(cfg.style.width, 11.5), sharex=True,
                            gridspec_kw={'height_ratios': [1.3, 1.8, 1.0, 1.0, 1.2, 1.3], 'hspace': 0.16})
    t = b.t
    ax = axs[0]
    for key, fit, col, lab in (('global_rfp', 'bleach_rfp', '#c51b7d', 'RFP'), ('global_gfp', 'bleach_gfp', '#1b7837', 'GFP')):
        y = b.get(key)
        if y is None:
            continue
        med = np.nanmedian(y)
        ax.plot(t, y / med, color=col, lw=0.9, label=lab)
    bl = (b.prod('bleach_fit').get('rfp') or {}).get('loss_pct')
    ax.set_ylabel('brightness\n(÷ median)')
    ax.legend(frameon=False, ncol=2, fontsize=8, loc='upper right',
              title=None if bl is None else f'RFP lost to bleaching: {bl:.0f} %', title_fontsize=8)
    ax = axs[1]
    z = b.get('zncc_tz')
    if z is None:
        _missing(ax, 'no per-plane registration score in the product')
    else:
        im = ax.imshow(z.T.astype(float), aspect='auto', cmap='viridis', vmin=np.nanpercentile(z, 2), vmax=1,
                       extent=(t[0], t[-1], z.shape[1] * UM, 0), interpolation='nearest')
        bt = b.get('bad_tz')
        if bt is not None and bt.any():
            tt, zz = np.nonzero(bt)
            ax.plot(t[tt], (zz + 0.5) * UM, ',', color='r', alpha=0.5)
        ax.set_ylabel('depth (µm)')
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025, label='registration\nscore')
        ax.set_title('registration score of every plane (red dots = plane flagged bad)', fontsize=8, loc='left', pad=2)
    ax = axs[2]
    zp = b.get('zncc_patch_mean_t')
    if zp is None or not np.isfinite(zp).any():
        _missing(ax, 'no local registration score in the product')
    else:
        ax.plot(t, zp, color='#2166ac', lw=0.8)
        ax.axhline(np.nanmedian(zp), color='0.5', lw=0.6, ls='--')
    ax.set_ylabel('registration\n(local, 1 = best)')
    ax = axs[3]
    r = b.get('bad_reason_t')
    names = list(BAD_BITS)
    if r is not None:
        r = r.astype(int)
        for i, k in enumerate(names):
            idx = np.flatnonzero((r & BAD_BITS[k]) > 0)
            ax.plot(t[idx], np.full(len(idx), i), '|', color='#b2182b', ms=9, mew=1.0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_ylabel(f'bad volumes\n({100 * np.mean(~b.ok):.0f} %)')
    ax = axs[4]
    for key, col, lab in (('missing_frac_t', '#b35806', 'tissue outside the field of view'),
                          ('invalid_frac_t', '#762a83', 'samples flagged in valid voxels'),
                          ('pooled_cover_t', '#1b7837', 'pooled coverage (1 = all present)')):
        if b.get(key) is not None:
            ax.plot(t, b[key], color=col, lw=0.9, label=lab)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel('fraction')
    ax.legend(ncol=3, fontsize=8, loc='center right', framealpha=0.8, edgecolor='none')
    ax = axs[5]
    ax.plot(t, b['S'], color='k', lw=0.9, label='global signal S')
    if b.get('null_region_t') is not None:
        ax.plot(t, b['null_region_t'], color='#d6604d', lw=0.9, label='null region (should stay flat)')
    ax.axhline(0, color='0.5', lw=0.5)
    ax.set_ylabel('ΔR/R0')
    ax.legend(frameon=False, ncol=2, fontsize=8, loc='upper left')
    ax.set_xlabel('time from the start of the recording (s)')
    for a in axs:
        _time_axis(a, b, bad=a is not axs[1], decision=decision)
    axs[0].set_title(f'Imaging quality over time  ·  {b.title()}   (dotted = encounter, grey = bad volumes)', fontsize=11)
    fig.subplots_adjust(top=0.955, bottom=0.055, left=0.085, right=0.955)
    return _save(fig, 'imaging', b, cfg)


def _kymo(ax, b, key, valid_key, cfg, title, lim=None):
    K = b.get(key)
    if K is None:
        _missing(ax, f'{key} not in the product')
        return None
    K = K.astype(float).copy()
    K[~b.ok] = np.nan
    val = b.get(valid_key)
    if val is not None:
        K[:, ~val.astype(bool)] = np.nan
    lim = lim or _lim(K, cfg.style.pct)
    ax.set_facecolor('0.85')
    im = ax.imshow(K.T, aspect='auto', cmap=cfg.style.cmap_signal, vmin=-lim, vmax=lim, interpolation='nearest',
                   extent=(b.t[0], b.t[-1], K.shape[1] * UM, 0))
    ax.set_ylabel('A-P (µm)\nanterior at top')
    ax.set_title(title, fontsize=8, loc='left', pad=2)
    return im


def fig_signal(b: Bundle, cfg: Config, decision=None):
    """The signal over the whole recording. Top: the global signal S (mean of the z-projection; thin = every
    volume, thick = smoothed). Middle: A-P kymograph of the voxel product. Bottom: A-P kymograph of the
    photon-pooled product (less noisy, covers more of the head). Grey = bad volumes or invalid A-P positions."""
    plt = _plt(cfg)
    fig, axs = plt.subplots(3, 1, figsize=(cfg.style.width, 8.2), sharex=True,
                            gridspec_kw={'height_ratios': [1, 1.5, 1.5], 'hspace': 0.14})
    S = b['S'].astype(float)
    _trace(axs[0], b, S, 'k', smooth_s=cfg.view.smooth_s)
    axs[0].axhline(0, color='0.5', lw=0.5)
    axs[0].set_ylabel('S (ΔR/R0)')
    _time_axis(axs[0], b, decision=decision)
    Kp = b.get('pooled_kymo_ap_t')
    lim = _lim(Kp if Kp is not None else b.get('kymo_ap_t', np.ones(1)), cfg.style.pct)
    cov = b.prod('coverage')
    im = _kymo(axs[1], b, 'kymo_ap_t', 'ap_valid', cfg,
               f"voxel product (noise per column {cov.get('kymo_noise_median', float('nan')):.3f})", lim)
    im2 = _kymo(axs[2], b, 'pooled_kymo_ap_t', 'pooled_ap_valid', cfg,
                f"photon-pooled product (noise per column {cov.get('pooled_kymo_noise_median', float('nan')):.3f})", lim)
    for a in axs[1:]:
        if b.t_enc is not None:
            a.axvline(b.t_enc, color='k', lw=1.0, ls=':')
    if im is not None or im2 is not None:
        fig.colorbar(im2 or im, ax=axs[1:], pad=0.01, fraction=0.02, label='ΔR/R0')
        fig.colorbar(im2 or im, ax=axs[0], pad=0.01, fraction=0.02).ax.set_visible(False)
    axs[2].set_xlabel('time from the start of the recording (s)')
    axs[0].set_title(f'Signal  ·  {b.title()}', fontsize=11)
    return _save(fig, 'signal', b, cfg)


def fig_behaviour(b: Bundle, cfg: Config, decision=None):
    """Every behaviour measure over the whole recording, with the global signal on top for reference. Thin lines =
    every volume, thick = smoothed. Red shading in the velocity row = reversals. Rows without data say why."""
    plt = _plt(cfg)
    fig, axs = plt.subplots(9, 1, figsize=(cfg.style.width, 15.5), sharex=True, gridspec_kw={'hspace': 0.14})
    sm = cfg.view.smooth_s
    kin = b.has_behaviour
    why = b.meta.get('kin_error') or 'not available'
    ax = axs[0]
    _trace(ax, b, b['S'], 'k', smooth_s=sm)
    ax.set_ylabel('S (ΔR/R0)')
    ax = axs[1]
    v = b.get('beh_velocity')
    if v is None or not np.isfinite(v).any():
        _missing(ax, 'no velocity in the product')
    else:
        _trace(ax, b, v * 1000.0, '#2166ac', smooth_s=sm)
        ax.axhline(0, color='0.4', lw=0.5)
        rev = b.get('beh_reversal')
        if rev is not None:
            for a, e in _runs(np.nan_to_num(rev) > 0.5):
                ax.axvspan(b.t[a], b.t[min(e, b.T) - 1], color='#d6604d', alpha=0.3, lw=0)
        if (b.meta.get('fingerprint') or {}).get('nir_format', 2) < 2:
            ax.text(0.01, 0.9, 'OLD NIR FILE: velocity sign is wrong', color='#b2182b', transform=ax.transAxes, fontsize=9)
    ax.set_ylabel('velocity (µm/s)\n+ = forward')
    ax = axs[2]
    sp = b.get('beh_speed')
    if sp is None or not np.isfinite(sp).any():
        _missing(ax, 'no speed in the product')
    else:
        _trace(ax, b, sp * 1000.0, '#4d4d4d', smooth_s=sm)
    ax.set_ylabel('speed (µm/s)')
    ax = axs[3]
    p = b.get('beh_pumping')
    if p is None or not np.isfinite(p).any():
        _missing(ax, 'pumping not labelled (nir/pumps.csv)')
    else:
        _trace(ax, b, p, '#b35806', smooth_s=sm)
    ax.set_ylabel('pumping (Hz)')
    ax = axs[4]
    if kin:
        ax.plot(b.t, b['v_post'], color='#762a83', lw=0.5, alpha=0.45, label='v_posture')
        ax.plot(b.t, b['vpost_up'], color='#762a83', lw=1.5, label='upper envelope (2 s)')
        ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    else:
        _missing(ax, why)
    ax.set_ylabel('posture velocity\n(rad/s)')
    ax = axs[5]
    if kin:
        ax.plot(b.t, b['motion_post'], color='#762a83', lw=0.8, alpha=0.8, label='posture term')
        ax.plot(b.t, b['motion_trans'], color='#4d4d4d', lw=0.8, alpha=0.8, label='translation term')
        ax.plot(b.t, b['motion'], color='#e08214', lw=1.7, label='motion energy')
        ax.axhline(1, color='0.6', lw=0.5, ls='--')
        ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper right')
    else:
        _missing(ax, why)
    ax.set_ylabel('motion energy\n(1 = this recording\'s\n95th percentile)')
    ax = axs[6]
    if kin:
        ax.plot(b.t, b['p_move'], color='#762a83', lw=1.0, label='P(move): posture')
        ax.plot(b.t, b['p_speed'], color='#4d4d4d', lw=1.0, label='P(speed): translation')
        ax.set_ylim(-0.03, 1.05)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    else:
        _missing(ax, why)
    ax.set_ylabel('amount of\nmovement (0-1)')
    ax = axs[7]
    if kin:
        ax.plot(b.t, b['nose_deg'], color='#1b7837', lw=0.5, alpha=0.6, label='nose angle (volume mean)')
        ax.plot(b.t, b['nose_env'], color='#00441b', lw=1.5, label='bending amplitude')
        ax.axhline(0, color='0.4', lw=0.5)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    else:
        _missing(ax, why)
    ax.set_ylabel('nose (deg)')
    ax = axs[8]
    if kin:
        ax.plot(b.t, b['nose_f_spec'], '.', color='#00441b', ms=2.5, label='bending frequency (while bending)')
        ax.set_ylabel('nose frequency\n(Hz)')
        a2 = ax.twinx()
        a2.plot(b.t, _smooth(b['nose_bending'], sm / b.dt), color='#b35806', lw=1.0)
        a2.set_ylim(0, 1.05)
        a2.set_ylabel('fraction of\ntime bending', color='#b35806')
    else:
        _missing(ax, why)
        ax.set_ylabel('nose frequency')
    ax.set_xlabel('time from the start of the recording (s)')
    for a in axs:
        _time_axis(a, b, decision=decision)
    axs[0].set_title(f'Behaviour  ·  {b.title()}', fontsize=11)
    fig.subplots_adjust(top=0.955, bottom=0.055, left=0.085, right=0.955)
    return _save(fig, 'behaviour', b, cfg)


def fig_tracking(b: Bundle, cfg: Config, decision=None):
    """Is the behaviour tracking trustworthy? Each row is a fraction per confocal volume (1 = every NIR frame of
    that volume is fine): the centreline, the nose checks, the three keypoints, the locomotion; bottom: NIR frames
    per volume (about 10; 0 = the volume has no behaviour). Dips mark stretches where behaviour is unreliable."""
    plt = _plt(cfg)
    if not b.has_behaviour:
        return _empty(plt, f"{b.label}: no 20 Hz behaviour ({b.meta.get('kin_error') or 'not available'})")
    k = b.meta['kin']
    fig, axs = plt.subplots(5, 1, figsize=(cfg.style.width, 8.6), sharex=True, gridspec_kw={'hspace': 0.16})
    rows = ((('spline_frac', '#2166ac', f"centreline found ({100 * k['spline_frac']:.0f} % of frames)"),
             ('kin_frac', '#762a83', f"long enough, off the edge ({100 * k['analysed_frac']:.0f} %)")), 'centreline'), \
           ((('nose_frac', '#1b7837', f"nose checks passed ({100 * k['nose_ok_frac']:.0f} %)"),), 'nose'), \
           (tuple((('kp_frac', i), c, f"{n} ({100 * k['kp_frac'][n]:.0f} %)")
                  for i, (n, c) in enumerate(zip(KP_NAMES, ('#1b7837', '#b35806', '#2166ac')))), 'keypoints\nconfident'), \
           ((('loco_frac', '#4d4d4d', f"velocity valid ({100 * k['loco_frac']:.0f} %)"),), 'locomotion')
    for ax, (lines, ylab) in zip(axs, rows):
        for key, col, lab in lines:
            y = b[key[0]][:, key[1]] if isinstance(key, tuple) else b[key]
            ax.plot(b.t, y, color=col, lw=0.9, label=lab)
        ax.set_ylim(-0.05, 1.08)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc='lower right')
    ax = axs[4]
    ax.plot(b.t, b['n_nir'], color='k', lw=0.8)
    ax.set_ylabel('NIR frames\nper volume')
    ax.set_xlabel('time from the start of the recording (s)')
    for a in axs:
        _time_axis(a, b, decision=decision)
    q = k.get('nose_qc') or {}
    axs[0].set_title(f"Tracking and synchronisation  ·  {b.label}  ·  NIR format {k['format_version']}, {k['fs']:.0f} Hz, "
                     f"worm length {k.get('median_length_um', float('nan')):.0f} µm  ·  nose checks: "
                     + ', '.join(f'{n} {100 * v:.0f} %' for n, v in q.items() if n != 'ok'), fontsize=10)
    fig.subplots_adjust(top=0.955, bottom=0.055, left=0.085, right=0.955)
    return _save(fig, 'tracking', b, cfg)


def fig_zoom(b: Bundle, cfg: Config, t0=None):
    """20 Hz close-ups (one column per window): speed and velocity, posture velocity with its envelope, and the
    nose angle with its amplitude. This is where tracking errors show: spikes in posture velocity, a nose angle
    that jumps, or gaps. Red shading = frames failing the nose checks; grey = no centreline. ``t0`` = window start
    times in s (default: spread over the recording)."""
    plt = _plt(cfg)
    if not b.has_behaviour:
        return _empty(plt, f"{b.label}: no 20 Hz behaviour ({b.meta.get('kin_error') or 'not available'})")
    w, n = cfg.view.zoom_s, cfg.view.n_zoom
    t20 = b.t20
    if t0 is None:
        t0 = np.linspace(b.t[0] + 0.08 * b.t[-1], b.t[-1] - w - 0.05 * b.t[-1], n)
    t0 = np.atleast_1d(np.asarray(t0, float))
    fig, axs = plt.subplots(3, len(t0), figsize=(cfg.style.width, 6.6), squeeze=False, sharex='col', sharey='row',
                            gridspec_kw={'hspace': 0.12, 'wspace': 0.05})
    for j, a0 in enumerate(t0):
        s = (t20 >= a0) & (t20 <= a0 + w)
        tt = t20[s]
        ax = axs[0, j]
        ax.plot(tt, b['speed20'][s], color='#4d4d4d', lw=0.9, label='speed')
        ax.plot(tt, b['vel20'][s], color='#2166ac', lw=0.9, label='velocity')
        ax.axhline(0, color='0.5', lw=0.5)
        ax.set_title(f'{a0:.0f} to {a0 + w:.0f} s' + ('' if b.t_enc is None else
                     ('  (before the encounter)' if a0 + w < b.t_enc else '  (after)' if a0 > b.t_enc else '  (encounter)')),
                     fontsize=9)
        ax = axs[1, j]
        ax.plot(tt, b['v_post20'][s], color='#762a83', lw=0.7, alpha=0.7, label='v_posture')
        ax.plot(tt, b['vpost_up20'][s], color='#40004b', lw=1.5, label='envelope')
        ax = axs[2, j]
        ax.plot(tt, b['nose_deg20'][s], color='#1b7837', lw=0.9, label='nose angle')
        ax.plot(tt, b['nose_env20'][s], color='#00441b', lw=1.4, label='amplitude')
        ax.axhline(0, color='0.5', lw=0.5)
        ax.set_xlabel('time from the start (s)')
        idx = np.flatnonzero(s)
        for row in range(3):
            a = axs[row, j]
            for mask, col in ((~b['spline_ok20'][s], '0.8'), (~b['nose_ok20'][s] & b['spline_ok20'][s], '#f4a582')):
                for r0, r1 in _runs(mask):
                    a.axvspan(t20[idx[r0]], t20[idx[min(r1, len(idx)) - 1]] + 0.05, color=col, lw=0, zorder=0)
            if b.t_enc is not None and a0 <= b.t_enc <= a0 + w:
                a.axvline(b.t_enc, color='k', ls=':', lw=1)
            a.set_xlim(a0, a0 + w)
    for row, lab in enumerate(('µm/s', 'posture velocity\n(rad/s)', 'nose (deg)')):
        axs[row, 0].set_ylabel(lab)
        axs[row, -1].legend(frameon=False, fontsize=8, loc='upper right', ncol=2)
    fig.suptitle(f'20 Hz close-ups  ·  {b.label}', fontsize=11)
    return _save(fig, 'zoom', b, cfg)


def _xcorr(x, y, max_lag: int):
    """Correlation of x(t) with y(t + lag) for lag in -max_lag .. max_lag (volumes), NaN-aware."""
    lags = np.arange(-max_lag, max_lag + 1)
    out = np.full(len(lags), np.nan)
    for i, L in enumerate(lags):
        a, c = (x[:len(x) - L], y[L:]) if L >= 0 else (x[-L:], y[:len(y) + L])
        ok = np.isfinite(a) & np.isfinite(c)
        if ok.sum() > 30 and a[ok].std() > 0 and c[ok].std() > 0:
            out[i] = np.corrcoef(a[ok], c[ok])[0, 1]
    return lags, out


def fig_coupling(b: Bundle, cfg: Config):
    """Signal against movement. Left: S and motion energy over time (each scaled to its own 1st-99th percentile).
    Middle: S against motion energy and against speed, one dot per volume (grey = before the encounter).
    Right: correlation of S with motion energy at different time shifts (positive = movement leads). A signal that
    simply mirrors movement at zero lag, in the same way before and after the encounter, suggests motion artifact;
    GFP controls show what artifact alone looks like."""
    plt = _plt(cfg)
    if not b.has_behaviour:
        return _empty(plt, f"{b.label}: no 20 Hz behaviour ({b.meta.get('kin_error') or 'not available'})")
    S = np.where(b.ok, b['S'].astype(float), np.nan)
    Ssm = _smooth(S, 3)
    mot, spd = b['motion'].astype(float), b['k_speed_um'].astype(float)
    fig = plt.figure(figsize=(cfg.style.width, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.4, 1, 1, 1.1], wspace=0.34, left=0.05, right=0.99, top=0.84, bottom=0.15)
    ax = fig.add_subplot(gs[0])
    n01 = lambda y: (y - np.nanpercentile(y, 1)) / max(np.nanpercentile(y, 99) - np.nanpercentile(y, 1), 1e-9)   # noqa
    ax.plot(b.t, n01(Ssm), color='k', lw=1.1, label='S')
    ax.plot(b.t, n01(mot), color='#e08214', lw=1.0, alpha=0.85, label='motion energy')
    _time_axis(ax, b)
    ax.set_ylim(-0.2, 1.35)
    ax.set_xlabel('time from the start of the recording (s)')
    ax.set_ylabel('scaled 0-1')
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    pre = (b.t < b.t_enc) if b.t_enc is not None else np.zeros(b.T, bool)
    for k, (x, lab) in enumerate(((mot, 'motion energy'), (spd, 'speed (µm/s)'))):
        ax = fig.add_subplot(gs[1 + k])
        ax.plot(x[pre], Ssm[pre], '.', color='0.6', ms=2.5, label='before')
        ax.plot(x[~pre], Ssm[~pre], '.', color='#2166ac', ms=2.5, alpha=0.6, label='after')
        rs = []
        for sel in (pre, ~pre):
            ok = sel & np.isfinite(x) & np.isfinite(Ssm)
            rs.append(np.corrcoef(x[ok], Ssm[ok])[0, 1] if ok.sum() > 20 else np.nan)
        ax.set_title(f'r = {rs[0]:.2f} before, {rs[1]:.2f} after', fontsize=9)
        ax.set_xlabel(lab)
        ax.set_ylabel('S (ΔR/R0)' if k == 0 else '')
        if k == 0:
            ax.legend(frameon=False, fontsize=8, markerscale=3)
    ax = fig.add_subplot(gs[3])
    L = int(round(60 / b.dt))
    for sel, col, lab in ((pre, '0.5', 'before'), (~pre, '#2166ac', 'after')):
        if sel.sum() > 3 * L:
            lags, c = _xcorr(np.where(sel, mot, np.nan), np.where(sel, Ssm, np.nan), L)
            ax.plot(lags * b.dt, c, color=col, lw=1.4, label=lab)
    ax.axvline(0, color='k', lw=0.5)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('time shift (s)\n+ = movement leads S')
    ax.set_ylabel('correlation')
    ax.legend(frameon=False, fontsize=8)
    pc = b.prod('posture_coupling').get('all') or {}
    fig.suptitle(f"Signal against movement  ·  {b.label}  ·  posture explains {100 * pc.get('frac_variance', np.nan):.0f} % "
                 f"of signal variance (median r {pc.get('median', np.nan):.2f}; shuffled {pc.get('null_median', np.nan):.2f})",
                 fontsize=11)
    return _save(fig, 'coupling', b, cfg)


PANELS = {'Signal': fig_signal, 'Signal maps': fig_signal_maps, 'Anatomy': fig_space, 'Usable voxels': fig_quality_maps,
          'Imaging quality': fig_imaging, 'Behaviour': fig_behaviour, 'Tracking': fig_tracking, 'Close-ups': fig_zoom,
          'Signal vs movement': fig_coupling}
TAKES_DECISION = (fig_signal, fig_imaging, fig_behaviour, fig_tracking)


# ----------------------------------------------------------------------------- cohort
def cohort_table(cfg: Config, recs=None):
    """One row per recording: a few numbers, how many checks warn / fail, what the checks alone suggest, the
    automatic scorecard of g5ht-processing, and your saved decision. Recordings without a QC cache are listed with
    ``state`` saying so."""
    import pandas as pd
    rows = []
    for r in (recs if recs is not None else QD.recordings(cfg)):
        d = QD.decision(r, cfg)
        dec = 'unreadable file' if d.error else d.state
        try:
            b = QD.load(r, cfg)
        except FileNotFoundError:
            rows.append({'recording': r.label, 'worm': r.worm, 'group': r.group, 'state': 'no QC cache', 'decision': dec})
            continue
        row = CK.summary(b, cfg)
        row.update(state='stale QC cache' if b.meta.get('stale') else 'ok', decision=dec,
                   aspects_off=', '.join(a for a, v in d.aspects.items() if not v) if d.reviewed else '', note=d.note)
        rows.append(row)
    df = pd.DataFrame(rows).set_index('recording')
    first = [c for c in ('worm', 'group', 'state', 'decision', 'suggested', 'scorecard', 'n_fail', 'n_warn', 'failed',
                         'duration_s', 'encounter_s', 'bad_volumes', 'ap_valid', 'behaviour', 'nose_ok') if c in df]
    return df[first + [c for c in df.columns if c not in first]]


def style_cohort(df):
    """The cohort table with decisions and suggestions coloured."""
    def col(v):
        v = str(v)
        for k, c in (('not usable', '#b2182b'), ('usable', '#1b7837'), ('unsure', '#b35806'), ('FAIL', '#b2182b'),
                     ('WARN', '#b35806'), ('PASS', '#1b7837'), ('no QC cache', '#b2182b'), ('stale', '#b35806')):
            if k in v:
                return f'color: {c}; font-weight: bold'
        return ''
    cols = [c for c in ('decision', 'suggested', 'scorecard', 'state') if c in df]
    fmt = {c: '{:.0%}' for c in ('bad_volumes', 'ap_valid', 'nose_ok') if c in df}
    return df.style.map(col, subset=cols).format(fmt, na_rep='–')


def fig_contact(cfg: Config, what: str = 'kymo', recs=None, ncols: int = 4):
    """Every recording side by side. ``what``: 'kymo' (photon-pooled A-P kymograph; x = time, y = A-P), 'zmip'
    (mean signal map after the encounter) or 'traces' (S in black, motion energy in orange, each scaled 0-1).
    Title colour = your decision (green usable, red not usable, orange unsure, grey undecided)."""
    plt = _plt(cfg)
    recs = list(recs if recs is not None else QD.recordings(cfg))
    items = []
    for r in recs:
        try:
            items.append((r, QD.load(r, cfg)))
        except FileNotFoundError:
            items.append((r, None))
    if not items:
        return _empty(plt, 'no recordings')
    nrow = int(np.ceil(len(items) / ncols))
    fig, axs = plt.subplots(nrow, ncols, figsize=(cfg.style.width, 1.75 * nrow + 0.6), squeeze=False)
    for ax in axs.ravel():
        ax.set_axis_off()
    for k, (r, b) in enumerate(items):
        ax = axs[k // ncols, k % ncols]
        ax.set_axis_on()
        ax.set_xticks([])
        ax.set_yticks([])
        d = QD.decision(r, cfg)
        ax.set_title(f"{r.label} ({r.group})", fontsize=8, color=DEC_COLOR.get(d.state.replace(' (stale)', ''), '0.35'),
                     fontweight='bold' if d.reviewed else 'normal', pad=2)
        if b is None:
            _missing(ax, 'no QC cache')
            continue
        ax.set_facecolor('0.85')
        if what == 'kymo':
            K = b.get('pooled_kymo_ap_t', b.get('kymo_ap_t'))
            if K is None:
                _missing(ax, 'no kymograph')
                continue
            K = K.astype(float).copy()
            K[~b.ok] = np.nan
            lim = _lim(K, cfg.style.pct)
            ax.imshow(K.T, aspect='auto', cmap=cfg.style.cmap_signal, vmin=-lim, vmax=lim, interpolation='nearest',
                      extent=(b.t[0], b.t[-1], K.shape[1] * UM, 0))
            if b.t_enc is not None:
                ax.axvline(b.t_enc, color='k', lw=0.8, ls=':')
            ax.text(0.99, 0.04, f'{b.t[-1]:.0f} s, ±{lim:.2g}', transform=ax.transAxes, ha='right', fontsize=7)
        elif what == 'zmip':
            img = b.get('zmip_mean_post', b['strip'].mean(0))
            lim = _lim(img, cfg.style.pct)
            ax.imshow(img, aspect='auto', cmap=cfg.style.cmap_signal, vmin=-lim, vmax=lim)
            ax.text(0.99, 0.04, f'±{lim:.2g}', transform=ax.transAxes, ha='right', fontsize=7)
        elif what == 'traces':
            ax.set_facecolor('w')
            n01 = lambda y: (y - np.nanpercentile(y, 1)) / max(np.nanpercentile(y, 99) - np.nanpercentile(y, 1), 1e-9)  # noqa
            ax.plot(b.t, n01(_smooth(np.where(b.ok, b['S'], np.nan), 3)), color='k', lw=0.8)
            if b.has_behaviour and np.isfinite(b['motion']).any():
                ax.plot(b.t, n01(b['motion'].astype(float)) - 1.2, color='#e08214', lw=0.8)
            if b.t_enc is not None:
                ax.axvline(b.t_enc, color='k', lw=0.8, ls=':')
            ax.set_xlim(b.t[0], b.t[-1])
        else:
            raise ValueError("what: 'kymo' | 'zmip' | 'traces'")
    fig.suptitle({'kymo': 'A-P kymograph of every recording (own colour scale; dotted = encounter)',
                  'zmip': 'Mean signal map after the encounter, every recording (own colour scale)',
                  'traces': 'S (black) and motion energy (orange) of every recording, each scaled 0-1'}[what], fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    if cfg.style.save:
        savefig(fig, f'cohort_{what}', QD.STUDY, formats=tuple(cfg.style.formats))
    return fig
