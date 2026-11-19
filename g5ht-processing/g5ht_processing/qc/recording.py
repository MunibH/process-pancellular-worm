"""Recording review: the figures and the scorecard that say whether a recording is usable.

    g5ht review [--nd2 PATH | --section S]        ->  <ds>/review/

Written per dataset (all read from ``preprocess/preprocessed.zarr`` and small label files)::

    behavior.png        velocity, speed, reversals, pumping, |head curvature| against time
    signal.png          global signal, voxel and photon-pooled A-P kymographs, with the speed below
    valid_extent.png    RFP z-projection with the valid footprint outlined and the valid A-P extent marked
    exclusions.png      where voxels and frames were lost, and why
    scorecard.json      numbers + PASS / WARN / FAIL with the reasons

Glossary: *volume* = one confocal z-stack (about 0.53 s); *A-P* = anterior-posterior axis (x, anterior
at x = 0); *footprint* = the worm's 2-D outline in the x-y plane; *valid* = kept by preprocessing;
*pooled* = photon-pooled over z (``preproc/pooled.py``); *encounter* = the volume the worm reaches food.

``scorecard(ds)`` is cheap (attributes and small arrays only) and is what ``g5ht review --table`` and the
review notebook tabulate over a datasets.txt section.
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib

if 'matplotlib.pyplot' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..preproc import io  # noqa: E402
from ..preproc.params import EXCL, FRAME_BAD  # noqa: E402

# colours (one validated palette: series, status, neutral ink / grid)
BLUE, ORANGE, AQUA, YELLOW, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6'
GOOD, WARN, SERIOUS, CRIT = '#0ca30c', '#fab219', '#ec835a', '#d03b3b'
INK, MUTED, GRID = '#0b0b0b', '#898781', '#e1e0d9'
STATUS_COLOR = {'PASS': GOOD, 'WARN': WARN, 'FAIL': CRIT}
FIGURES = ('behavior', 'signal', 'valid_extent', 'exclusions')

# thresholds of the verdict (fractions)
FAIL_BAD_FRAMES, WARN_BAD_FRAMES = 0.40, 0.15
FAIL_AP, WARN_AP = 0.50, 0.80
WARN_FOOTPRINT = 0.70


def review_dir(ds) -> str:
    d = os.path.join(io.out_dir_from(ds), 'review')
    os.makedirs(d, exist_ok=True)
    return d


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _shade_bad(ax, t, frame_ok):
    bad = ~np.asarray(frame_ok, bool)
    d = np.diff(np.r_[0, bad.astype(int), 0])
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.axvspan(t[s], t[min(e, len(t) - 1)], color=MUTED, alpha=0.22, lw=0)


def _encounter(ax, pp, t, label=False):
    f = pp.encounter_frame
    if f is not None and 0 <= int(f) < len(t):
        ax.axvline(t[int(f)], color=INK, lw=1.0, ls='--')
        if label:
            ax.annotate(f"encounter ({pp.meta['encounter']['source']})", (t[int(f)], 1.0), xycoords=('data', 'axes fraction'),
                        xytext=(3, -2), textcoords='offset points', va='top', fontsize=8, color=INK)


def _get(pp, name):
    return np.asarray(getattr(pp, name), float) if pp.has(name) else None


# ------------------------------------------------------------------------------------ figures
def fig_behavior(pp):
    """Behaviour on the volume clock. Grey bands = volumes preprocessing dropped; dashed line = encounter."""
    t = np.asarray(pp.t_s, float)
    rows = [('beh_velocity', 'velocity (mm/s)\n> 0 forward', BLUE), ('beh_speed', 'speed (mm/s)', BLUE),
            ('beh_reversal', 'reversal\n(fraction of volume)', ORANGE), ('beh_pumping', 'pumping (Hz)', AQUA),
            ('beh_posture_head_curv', '|head curvature|\n(rad)', VIOLET)]
    have = [(k, lab, c) for k, lab, c in rows if pp.has(k)]
    missing = [k[4:] for k, _, _ in rows if not pp.has(k)]
    n = max(1, len(have))
    fig, axes = plt.subplots(n, 1, figsize=(12, 1.7 * n + 0.8), sharex=True, squeeze=False)
    axes = axes[:, 0]
    if not have:
        axes[0].text(0.5, 0.5, 'no behaviour traces in preprocessed.zarr (run `g5ht nir run`, then `g5ht preprocess`)',
                     ha='center', va='center', transform=axes[0].transAxes)
    for ax, (k, lab, c) in zip(axes, have):
        y = _get(pp, k)[:len(t)]
        if k == 'beh_posture_head_curv':
            y = np.abs(y)
        ax.plot(t[:len(y)], y, lw=0.9, color=c)
        if k == 'beh_velocity':
            ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylabel(lab, fontsize=8)
        _style(ax)
        _shade_bad(ax, t, pp.frame_ok)
        _encounter(ax, pp, t, label=ax is axes[0])
    axes[-1].set_xlabel('time (s)')
    title = 'Behaviour (NIR camera, per confocal volume)'
    if missing:
        title += '   |   not available: ' + ', '.join(missing) + (' (pumping needs hand labels in nir/pumps.csv)' if 'pumping' in missing else '')
    fig.suptitle(title, fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def _kymo(ax, fig, K, t, um, vmax, title):
    im = ax.imshow(K.T, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest',
                   extent=[t[0], t[-1], K.shape[1] * um, 0])
    ax.set_ylabel('A-P position (um)\nanterior at 0', fontsize=8)
    ax.set_title(title, fontsize=9, loc='left')
    ax.tick_params(colors=MUTED, labelsize=8)
    fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01).set_label('dR/R0', fontsize=8)


def fig_signal(pp):
    """Signal over time: global trace, A-P kymographs (voxel mean and photon-pooled) and speed.

    Kymograph = signal at each A-P position (rows) against time (columns): a 2-D picture of where
    along the worm the signal changes and when. White = baseline, red = above, blue = below.
    Blank (white-grey) rows are A-P positions outside the valid extent; grey bands = dropped volumes.
    """
    t = np.asarray(pp.t_s, float)
    um = float(pp.meta['voxel_size_um_zyx'][2])
    ok = np.asarray(pp.frame_ok, bool)
    kv = np.where(ok[:, None], _get(pp, 'kymo_ap_t'), np.nan)
    kp = _get(pp, 'pooled_kymo_ap_t')
    if kp is not None:
        kp = np.where(ok[:, None], kp, np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = kp if kp is not None else kv
        vmax = float(max(0.2, np.nanpercentile(np.abs(ref), 97))) if np.isfinite(ref).any() else 1.0
        g_v = np.nanmean(kv, axis=1)
        g_p = np.nanmean(kp, axis=1) if kp is not None else None
    n = 3 + (kp is not None)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.3 * n + 0.6), sharex=True,
                             gridspec_kw={'height_ratios': [1.1] + [2.0] * (n - 2) + [1.0]})
    ax = axes[0]
    ax.plot(t, g_v, lw=1.0, color=BLUE, label='mean of valid voxels')
    if g_p is not None:
        ax.plot(t, g_p, lw=1.0, color=ORANGE, label='photon-pooled')
        ax.legend(fontsize=8, frameon=False, ncol=2, loc='lower right', bbox_to_anchor=(1.0, 1.0))
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel('dR/R0\n(mean over A-P)', fontsize=8)
    _style(ax)
    _shade_bad(ax, t, ok)
    _encounter(ax, pp, t, label=True)
    c = (pp.meta.get('coverage') or {})
    _kymo(axes[1], fig, kv, t, um, vmax,
          f"A-P kymograph, mean over valid voxels per column (valid A-P extent {100 * c.get('ap_valid_frac', np.nan):.0f}% of the worm)")
    if kp is not None:
        _kymo(axes[2], fig, kp, t, um, vmax,
              f"A-P kymograph, photon-pooled (valid A-P extent {100 * c.get('pooled_ap_valid_frac', np.nan):.0f}% of the worm)")
    for a in axes[1:-1]:
        _encounter(a, pp, t)
    ax = axes[-1]
    sp = _get(pp, 'beh_speed')
    if sp is not None:
        ax.plot(t[:len(sp)], sp[:len(t)], lw=0.9, color=AQUA)
    else:
        ax.text(0.5, 0.5, 'no speed trace', ha='center', va='center', transform=ax.transAxes, color=MUTED)
    ax.set_ylabel('speed (mm/s)', fontsize=8)
    ax.set_xlabel('time (s)')
    _style(ax)
    _shade_bad(ax, t, ok)
    _encounter(ax, pp, t)
    # colourbars shrink the image axes: give the line panels the same width so time lines up
    fig.tight_layout()
    x0, w = axes[1].get_position().x0, axes[1].get_position().width
    for a in (axes[0], axes[-1]):
        p = a.get_position()
        a.set_position([x0, p.y0, w, p.height])
    return fig


def _spans(mask):
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def fig_valid_extent(pp):
    """RFP z-projection (maximum over z of the time-median RFP) with what preprocessing kept.

    Outlines: worm footprint (grey), footprint with at least one valid voxel (blue), photon-pooled valid
    footprint (orange). Bars under the image: the valid A-P extent for the voxel kymograph and for the
    pooled one; gaps in a bar are A-P positions without a usable signal.
    """
    b = int(pp.meta['params']['bin_hw'])
    um = float(pp.meta['voxel_size_um_zyx'][2]) / b                       # native pixel size
    rfp = np.asarray(pp.rfp_ref_native, float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        img = np.nanmax(rfp, axis=0)
    H, W = img.shape
    up = lambda m: np.repeat(np.repeat(np.asarray(m, bool), b, 0), b, 1)  # noqa: E731
    tis = up((np.asarray(pp.tissue_frac) >= pp.meta['params']['min_tissue_frac']).any(0))
    val = up(np.asarray(pp.valid_mask).any(0))
    pv = up(np.asarray(pp.pooled_valid)) if pp.has('pooled_valid') else None
    ext = [0, W * um, H * um, 0]
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, gridspec_kw={'height_ratios': [5, 1.1]})
    lo, hi = np.nanpercentile(img, [1, 99.7])
    ax.imshow(img, cmap='gray', vmin=lo, vmax=hi, extent=ext, aspect='equal', interpolation='nearest')

    def outline(m, color, lw):
        if m is not None and m.any():
            ax.contour(np.pad(m, ((0, H - m.shape[0]), (0, W - m.shape[1])))[:H, :W].astype(float), levels=[0.5],
                       colors=[color], linewidths=lw, extent=[0, W * um, 0, H * um], origin='upper')

    outline(tis, '#c3c2b7', 0.8)
    outline(val, '#5598e7', 1.1)
    outline(pv, ORANGE, 1.1)
    try:                                                               # hand-drawn ROIs, when labelled
        from ..preproc.access import load_roi, roi_color
        roi, names = load_roi(pp.out_dir)
        for i, nm in enumerate(names):
            m = (roi == i + 1).any(0)
            if m.any():
                ax.contour(m.astype(float), levels=[0.5], colors=[roi_color(nm, i)], linewidths=0.8, linestyles=':',
                           extent=[0, W * um, 0, H * um], origin='upper')
                yy, xx = np.nonzero(m)
                ax.annotate(nm.replace('_', ' '), (xx.mean() * um, yy.min() * um), fontsize=6.5, color='white',
                            ha='center', va='bottom')
    except Exception:  # noqa: BLE001  (no roi.tif)
        pass
    c = pp.meta.get('coverage') or {}
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color='#c3c2b7', lw=1.2, label='worm footprint'),
          Line2D([], [], color='#5598e7', lw=1.4, label=f"valid voxels ({100 * c.get('footprint_valid_frac', np.nan):.0f}% of footprint)")]
    if pv is not None:
        hs.append(Line2D([], [], color=ORANGE, lw=1.4,
                         label=f"photon-pooled valid ({100 * c.get('pooled_footprint_valid_frac', np.nan):.0f}% of footprint)"))
    ax.legend(handles=hs, fontsize=8, loc='upper left', bbox_to_anchor=(1.005, 1.0), frameon=False)
    ax.set_ylabel('D-V position (um)', fontsize=8)
    ax.set_title('RFP z-projection with the valid region (anterior at x = 0)', fontsize=10, loc='left')
    ax.tick_params(colors=MUTED, labelsize=8)

    xb = float(pp.meta['voxel_size_um_zyx'][2])
    bars = [('voxel', _get(pp, 'ap_valid'), BLUE, c.get('ap_valid_frac'))]
    if pp.has('pooled_ap_valid'):
        bars.append(('pooled', _get(pp, 'pooled_ap_valid'), ORANGE, c.get('pooled_ap_valid_frac')))
    worm_x = (np.asarray(pp.tissue_frac) >= pp.meta['params']['min_tissue_frac']).any((0, 1))
    for i, (name, m, col, frac) in enumerate(bars):
        y = len(bars) - 1 - i
        for s, e in _spans(worm_x):
            axb.barh(y, (e - s) * xb, left=s * xb, height=0.55, color='#f0efec', edgecolor='#c3c2b7', lw=0.6)
        if m is not None:
            for s, e in _spans(m > 0):
                axb.barh(y, (e - s) * xb, left=s * xb, height=0.55, color=col, lw=0)
            sp = _spans(m > 0)
            txt = (f"{name}: {100 * (frac or 0):.0f}% of the worm's A-P length valid"
                   + (f" ({sp[0][0] * xb:.0f}-{sp[-1][1] * xb:.0f} um)" if sp else ''))
        else:
            txt = f'{name}: not available (re-run g5ht preprocess)'
        axb.annotate(txt, (W * um, y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8, color=INK,
                     annotation_clip=False)
    axb.set_yticks([])
    axb.set_ylim(-0.6, len(bars) - 0.4)
    axb.set_xlabel('A-P position (um)')
    axb.set_title('valid A-P extent (pale = worm, colour = usable signal)', fontsize=9, loc='left')
    axb.spines[['top', 'right', 'left']].set_visible(False)
    axb.tick_params(colors=MUTED, labelsize=8)
    fig.subplots_adjust(right=0.74, hspace=0.25)
    return fig


def sole_reasons(reason, tissue) -> dict:
    """{reason: fraction of in-mask voxels excluded for that reason ALONE}, plus 'several' and 'valid'."""
    r = np.asarray(reason)[tissue]
    n = max(r.size, 1)
    out = {k: float((r == b).sum() / n) for k, b in EXCL.items() if k != 'outside_tissue'}
    out['valid'] = float((r == 0).sum() / n)
    out['several reasons'] = max(0.0, 1.0 - out['valid'] - sum(v for k, v in out.items() if k != 'valid'))
    return out


def fig_exclusions(pp):
    """Where data was lost. Left: voxels per z-plane inside the 2-D mask vs kept (the mask is one outline
    through every plane, so planes above/below the worm are dim and rightly dropped). Middle: why in-mask
    voxels were excluded. Right: which volumes were dropped, by reason."""
    t = np.asarray(pp.t_s, float)
    reason = np.asarray(pp.exclude_reason)
    tissue = (reason & EXCL['outside_tissue']) == 0
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={'width_ratios': [1, 1.25, 1.6]})
    ax = axes[0]
    z = np.arange(reason.shape[0])
    ax.barh(z, tissue.sum((1, 2)), color='#cde2fb', height=0.8, label='inside the 2-D mask')
    ax.barh(z, np.asarray(pp.valid_mask).sum((1, 2)), color=BLUE, height=0.8, label='valid')
    ax.invert_yaxis()
    ax.set_xlabel('voxels')
    ax.set_ylabel('z-plane')
    ax.set_title('voxels per z-plane', fontsize=9, loc='left')
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID, lw=0.6)

    ax = axes[1]
    sr = sole_reasons(reason, tissue)
    items = sorted(((k, v) for k, v in sr.items() if k != 'valid' and v >= 0.002), key=lambda kv: kv[1])
    items.append(('valid', sr['valid']))
    names = [k.replace('_', ' ') for k, _ in items]
    vals = [100 * v for _, v in items]
    bars = ax.barh(names, vals, color=[BLUE if k == 'valid' else MUTED for k, _ in items], height=0.62)
    for bar, v in zip(bars, vals):
        ax.annotate(f'{v:.1f}%', (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(3, 0),
                    textcoords='offset points', va='center', fontsize=8, color=INK)
    ax.set_xlim(0, max(vals) * 1.18 + 1)
    ax.set_xlabel('% of in-mask voxels')
    ax.set_title('in-mask voxels: kept, or excluded for one reason alone', fontsize=9, loc='left')
    _style(ax)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID, lw=0.6)

    ax = axes[2]
    br = np.asarray(pp.bad_reason_t)
    names_t = list(FRAME_BAD)
    M = np.stack([(br & FRAME_BAD[k]) > 0 for k in names_t]).astype(float)
    ax.imshow(M, aspect='auto', cmap='Greys', vmin=0, vmax=1.6, interpolation='nearest',
              extent=[t[0], t[-1], len(names_t) - 0.5, -0.5])
    ax.set_yticks(range(len(names_t)))
    ax.set_yticklabels([f'{k} ({100 * M[i].mean():.1f}%)' for i, k in enumerate(names_t)], fontsize=8)
    ax.set_xlabel('time (s)')
    nd = int(np.asarray(pp.volume_dropped).sum()) if pp.has('volume_dropped') else 0
    ax.set_title(f'dropped volumes by reason: {int((br > 0).sum())} of {len(br)} ({100 * (br > 0).mean():.1f}%)'
                 + (f'; {nd} never reached the registered data' if nd else ''), fontsize=9, loc='left')
    ax.tick_params(colors=MUTED, labelsize=8)
    _encounter(ax, pp, t)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------ scorecard
def _registration_ncc(out_dir):
    """Median NCC to the fixed frame from `g5ht validate`, or None."""
    for sub in ('finetuned', 'registration'):
        p = os.path.join(out_dir, 'validation', sub, 'registration_per_frame.csv')
        if os.path.exists(p):
            try:
                import pandas as pd
                return float(pd.read_csv(p)['ncc'].median())
            except Exception:  # noqa: BLE001
                pass
    return None


def scorecard(target) -> dict:
    """Usability numbers and verdict of one dataset (cheap: attributes + small arrays).

    Returns a flat dict; ``verdict`` is PASS / WARN / FAIL / MISSING and ``reasons`` lists why.
    """
    out_dir = io.out_dir_from(target)
    name = os.path.basename(out_dir)
    sc = {'dataset': name, 'out_dir': out_dir, 'verdict': 'MISSING', 'reasons': [], 'labels_todo': ''}
    labels = {'encounter_json': os.path.exists(os.path.join(out_dir, 'qc', 'encounter.json')),
              'roi_tif': os.path.exists(os.path.join(out_dir, 'roi.tif')),
              'pumps_csv': os.path.exists(os.path.join(out_dir, 'nir', 'pumps.csv'))}
    sc.update(labels)
    rd = os.path.join(out_dir, 'review')
    sc['review_figures'] = all(os.path.exists(os.path.join(rd, f'{k}.png')) for k in FIGURES)
    sc['review_movies'] = all(os.path.exists(os.path.join(rd, f'{k}.mp4')) for k in ('mip_z', 'mip_y', 'mip_x', 'mip_all'))
    if not os.path.exists(io.output_path(out_dir)):
        sc['reasons'] = ['not preprocessed (run `g5ht preprocess`)']
        return sc
    pp = io.load_preprocessed(out_dir)
    m = pp.meta
    T = int(m['shape_tzhw'][0])
    br = np.asarray(pp.bad_reason_t)
    cov = m.get('coverage') or {}
    enc = m.get('encounter') or {}
    control = (m.get('baseline') or {}).get('dataset_kind') == 'gfp_control'
    n_drop = int(np.asarray(pp.volume_dropped).sum()) if pp.has('volume_dropped') else None
    sc.update({
        'kind': 'gfp_control' if control else 'sensor', 'n_volumes': T, 'duration_s': float(pp.t_s[-1] - pp.t_s[0]),
        'preprocessed_at': m.get('created_at'), 'schema': f"{m.get('schema_version')}.{m.get('schema_minor', 0)}",
        'bad_frame_frac': float((br > 0).mean()),
        **{f'bad_{k}_frac': float(((br & b) > 0).mean()) for k, b in FRAME_BAD.items()},
        'n_volumes_dropped': n_drop,
        'valid_3d_frac': m['mask']['pct_valid_of_tissue'] / 100.0,
        'footprint_valid_frac': cov.get('footprint_valid_frac'),
        'pooled_footprint_valid_frac': cov.get('pooled_footprint_valid_frac'),
        'ap_valid_frac': cov.get('ap_valid_frac'), 'pooled_ap_valid_frac': cov.get('pooled_ap_valid_frac'),
        'kymo_noise': cov.get('kymo_noise_median'), 'pooled_kymo_noise': cov.get('pooled_kymo_noise_median'),
        'encounter_volume': enc.get('frame'), 'encounter_time_s': enc.get('time_s'), 'encounter_source': enc.get('source'),
        'baseline_source': (m.get('baseline') or {}).get('source'),
        'has_behavior': pp.has('beh_velocity'), 'has_pumping': pp.has('beh_pumping'),
        'posture_coupling': ((m.get('posture_coupling') or {}).get('all') or {}).get('median'),
        'registration_ncc': _registration_ncc(out_dir),
    })
    fail, warn = [], []
    stale = int(m.get('schema_minor', 0)) < 2
    if stale:
        warn.append('preprocessed with an older version (no pooled product / volume grid): re-run `g5ht preprocess`')
    bf = sc['bad_frame_frac']
    (fail if bf > FAIL_BAD_FRAMES else warn if bf > WARN_BAD_FRAMES else []).append(f'{100 * bf:.0f}% of volumes dropped')
    ap = sc['pooled_ap_valid_frac'] if sc['pooled_ap_valid_frac'] is not None else sc['ap_valid_frac']
    if ap is not None:
        (fail if ap < FAIL_AP else warn if ap < WARN_AP else []).append(f'valid A-P extent covers {100 * ap:.0f}% of the worm')
    fp = sc['pooled_footprint_valid_frac'] if sc['pooled_footprint_valid_frac'] is not None else sc['footprint_valid_frac']
    if fp is not None and fp < WARN_FOOTPRINT:
        warn.append(f'valid footprint covers {100 * fp:.0f}% of the worm')
    if not control:
        src = enc.get('source')
        if src == 'none':
            warn.append('no encounter label (percentile baseline): label it with `g5ht encounter set` or the notebook')
        elif src == 'auto':
            warn.append('encounter inferred from data, not confirmed')
        elif src == 'metadata':
            warn.append('encounter from metadata.json, not confirmed in qc/encounter.json'
                        + (' (this recording has dropped volumes: check the volume number)' if n_drop else ''))
    if not sc['has_behavior']:
        warn.append('no behaviour traces (run `g5ht nir run`)')
    # labels that are still to do: listed, but they say nothing about the quality of the recording
    todo = []
    if not control and enc.get('source') != 'manual':
        todo.append('encounter')
    if not labels['roi_tif']:
        todo.append('roi')
    if not labels['pumps_csv']:
        todo.append('pumps')
    sc['labels_todo'] = ', '.join(todo)
    sc['reasons'] = fail + warn
    sc['verdict'] = 'FAIL' if fail else 'WARN' if warn else 'PASS'
    sc['n_fail'] = len(fail)
    return sc


def scorecard_table(datasets):
    """One scorecard row per dataset -> pandas DataFrame (errors become a MISSING row with the message)."""
    import pandas as pd
    rows = []
    for d in datasets:
        try:
            rows.append(scorecard(d))
        except Exception as e:  # noqa: BLE001  (one broken dataset must not hide the others)
            rows.append({'dataset': os.path.basename(io.out_dir_from(d)), 'out_dir': io.out_dir_from(d), 'verdict': 'MISSING',
                         'reasons': [f'{type(e).__name__}: {e}']})
    df = pd.DataFrame(rows)
    df['reasons'] = df['reasons'].map(lambda r: '; '.join(r) if isinstance(r, (list, tuple)) else r)
    return df


# ------------------------------------------------------------------------------------ driver
def run(target, force: bool = False, verbose: bool = True) -> dict:
    """``g5ht review`` for one dataset: write the figures and scorecard.json into ``<ds>/review/``."""
    out_dir = io.out_dir_from(target)
    rd = review_dir(out_dir)
    sc_path = os.path.join(rd, 'scorecard.json')
    pp_path = io.output_path(out_dir)
    fresh = (os.path.exists(sc_path) and os.path.exists(pp_path)
             and os.path.getmtime(sc_path) >= os.path.getmtime(os.path.join(pp_path, 'zarr.json')
                                                                if os.path.exists(os.path.join(pp_path, 'zarr.json')) else pp_path)
             and all(os.path.exists(os.path.join(rd, f'{k}.png')) for k in FIGURES))
    if fresh and not force:
        if verbose:
            print(f'[review] up to date: {rd}')
        return io.read_json(sc_path)
    if os.path.exists(pp_path):
        pp = io.load_preprocessed(out_dir)
        makers = {'behavior': fig_behavior, 'signal': fig_signal, 'valid_extent': fig_valid_extent, 'exclusions': fig_exclusions}
        for k in FIGURES:
            try:
                fig = makers[k](pp)
                fig.savefig(os.path.join(rd, f'{k}.png'), dpi=120, bbox_inches='tight', facecolor='white')
                plt.close(fig)
            except Exception as e:  # noqa: BLE001  (write the other figures and the scorecard anyway)
                print(f'[review] figure {k} failed: {type(e).__name__}: {e}')
    sc = scorecard(out_dir)
    io.write_json(sc_path, sc)
    if verbose:
        print(f"[review] {sc['dataset']}: {sc['verdict']}" + ''.join(f'\n    - {r}' for r in sc['reasons']) + f'\n    -> {rd}')
    return sc
