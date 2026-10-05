"""QC figures, PASS/WARN report, summary.json and a self-contained HTML report (stage B).

Works on the in-memory stage-B result or on a loaded ``Preprocessed`` (same attribute names)::

    python -m g5ht_preproc.qc /path/to/worm.nd2      # regenerate QC for an existing output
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
                 '#4363d8', '#42d4f4', '#f032e6', '#bfef45']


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
    maps = {'R0 (primary, baseline GFP/RFP)': r.R0_pre if r.meta['baseline']['source'] == 'pre_encounter' else r.R0_pct,
            'SNR (QC only)': r.snr_map, 'weight (1/noise^2)': r.weight, 'finite fraction': r.finite_frac,
            'bad-sample fraction': r.bad_sample_frac, 'RFP excess noise': r.rfp_excess}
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
        bs = r.bad_sample[:, z, y, x]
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
    t = r.t_s
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        kymo = np.nanmean(r.zmip, axis=1)          # (T, W)
        lo, hi = np.nanpercentile(kymo, [2, 98]) if np.isfinite(kymo).any() else (0, 1)
    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(kymo.T, aspect='auto', cmap='magma', vmin=lo, vmax=hi,
                   extent=[t[0], t[-1], kymo.shape[1], 0], interpolation='nearest')
    _mark_encounter(ax, r, t)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('A-P position (binned px)')
    ax.set_title('kymograph: z-MIP of dRR0_filtered, mean over D-V')
    fig.colorbar(im, ax=ax, fraction=0.02, label='dR/R0')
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
    add(enc['source'] == 'manual', f"encounter = {enc['frame']} (source: {enc['source']})")
    add(m['baseline']['source'] == 'pre_encounter',
        f"baseline = {m['baseline']['source']} {m['baseline'].get('window') or ''} {m['baseline'].get('reason', '')}")
    with np.errstate(all='ignore'):
        v = r.valid_mask
        fin = float(np.isfinite(r.dRR0_filtered[r.frame_ok][:, v]).mean()) if v.any() else 0.0
    add(fin >= 0.95, f'{100 * fin:.1f}% finite dRR0_filtered (valid voxels, good frames)')
    bl = m['bleach_fit']['rfp']
    if bl.get('ok'):
        out.append(('INFO', f"RFP bleaching {bl['loss_pct']:.0f}% over the recording (tau {bl['tau_s']:.0f}s)"))
    with np.errstate(all='ignore'):
        out.append(('INFO', f'median SNR (valid, QC only) = {np.nanmedian(r.snr_map[v]):.2f}'))
    for w in enc.get('warnings', []):
        out.append(('WARN', w))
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
        'noise_model': m['noise_model'],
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
    ('kymograph', 'Kymograph', 'Space-time view of the analysis-ready signal.'),
]


def make_report(r, out_dir: str, behavior=None) -> str:
    """Write all figures, qc_report.txt, summary.json and report.html into preprocess/qc/."""
    d = io.qc_dir(out_dir)
    makers = {'population': lambda: fig_population(r, behavior), 'encounter': lambda: fig_encounter(r),
              'frames': lambda: fig_frames(r), 'mask': lambda: fig_mask(r), 'noise': lambda: fig_noise(r),
              'voxel_maps': lambda: fig_voxel_maps(r), 'traces': lambda: fig_traces(r),
              'kymograph': lambda: fig_kymograph(r)}
    imgs = {}
    for key, _, _ in FIGURES:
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
<p class="muted">Generated {datetime.now():%Y-%m-%d %H:%M} by g5ht_preproc.qc</p>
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
