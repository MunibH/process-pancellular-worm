"""Figures + self-contained HTML report for a dimensionality-reduction run (and cross-dataset page)."""
from __future__ import annotations

import base64
import html
import io as _io
import os
from datetime import datetime

import numpy as np

from . import plots as P
from .constants import METHOD_LABELS

CSS = """
:root { --bg:#fff; --fg:#1b1b1b; --muted:#666; --card:#f6f6f4; --line:#e3e3e3; }
@media (prefers-color-scheme: dark) { :root { --bg:#16171a; --fg:#e8e8e8; --muted:#a0a0a0; --card:#202226; --line:#333; }
  img { background:#fff; } }
body { background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,sans-serif; margin:0 auto; max-width:1250px; padding:16px; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:16px; margin:26px 0 4px; border-bottom:1px solid var(--line); }
.muted { color:var(--muted); } img { max-width:100%; border-radius:6px; margin:6px 0; }
.card { background:var(--card); border-radius:8px; padding:10px 14px; margin:10px 0; }
table { border-collapse:collapse; font-size:12px; } td,th { padding:3px 10px 3px 0; text-align:left; vertical-align:top; }
.warn { color:#b35900; } .wrap { overflow-x:auto; }
"""


def _png(fig, path=None, dpi=105) -> str:
    import matplotlib.pyplot as plt
    if path:
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
    buf = _io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_report(res) -> str:
    d, val, decs, out = res.d, res.val, res.decs, res.out
    fdir = os.path.join(out, 'figures')
    os.makedirs(fdir, exist_ok=True)
    sections = []

    def add(title, caption, figs, key):
        figs = figs if isinstance(figs, list) else [figs]
        imgs = []
        for i, f in enumerate(figs):
            try:
                imgs.append(_png(f, os.path.join(fdir, f'{key}{"_" + str(i) if len(figs) > 1 else ""}.png')))
            except Exception as e:  # noqa: BLE001
                print(f'[report] {key} failed: {e}')
        sections.append((title, caption, imgs))

    def safe(fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            print(f'[report] {getattr(fn, "__name__", fn)} failed: {type(e).__name__}: {e}')
            return []

    add('Dimensionality', 'Left: PCA eigen-spectrum vs a within-epoch circular-shift null (conservative for slow/'
        'oscillatory signals). Middle: SVCA reliable variance on held-out time with spatially split voxels (primary '
        'rank criterion). Right: bi-cross-validated reconstruction vs rank with noise ceilings.',
        safe(P.fig_dimensionality, val['null'], val['svca'], val['cv'], val['rank']), 'dimensionality')
    add('Epoch capture', 'How much of each epoch\'s held-out structure a joint subspace captures relative to a subspace '
        'fitted on that epoch alone (1 = nothing lost), for each epoch-balancing strategy.',
        safe(P.fig_epoch_capture, val['epoch_capture']), 'epoch_capture')
    for name in ('pca', 'ica'):
        if name in decs:
            add(f'{METHOD_LABELS[name]}: components', 'Time course (black = encounter, red = bad frames, orange = speed), '
                'power spectrum, top/side signed projections over the RFP anatomy, ROI loading, statistics and flags.',
                safe(P.fig_gallery, d, decs[name], None, val['reliability'].get(name), val['flags'].get(name), 'speed'),
                f'{name}_gallery')
            add(f'{METHOD_LABELS[name]}: reliability', 'Split-half (alternating time blocks) and block-bootstrap '
                'reproducibility; principal angles between split-half subspaces.',
                safe(P.fig_reliability, decs[name], val['reliability'].get(name, {})), f'{name}_reliability')
            sc = val['screens'][name]
            add(f'{METHOD_LABELS[name]}: artifact screens', 'Correlation with preprocessing QC traces, edge dominance, '
                'similarity to the noise map, slow-drift power.', safe(P.fig_qc, decs[name], sc['qc'], sc['spatial'],
                                                                       sc['spectral']), f'{name}_screens')
    if 'pca' in decs:
        from .validation import bicv_r2
        r2, r2v = bicv_r2(d, decs['pca'].spatial_scaled, d.fit_rows & d.test_ok)
        add('Where the components explain variance', f'Per-voxel bi-cross-validated R² of the PCA subspace '
            f'(overall {r2:.2f}).', safe(P.fig_r2_map, d, r2v), 'r2_map')
        add('State space', 'Trajectory in the first PCs coloured by time from the encounter.',
            safe(P.fig_state_space, d, decs['pca']), 'state_space')
    if 'parcels' in decs:
        add('Parcellation', 'Contiguous parcels (Ward with grid connectivity on the PCA-denoised embedding); K chosen '
            'by held-out leave-one-out prediction.', safe(P.fig_parcels, d, decs['parcels'], val.get('parcel_sweep')),
            'parcels')
        add('Spatiotemporal spread', 'Left: lag of peak cross-correlation between nearby parcels vs A-P separation with '
            'wave (lag ∝ distance) and diffusion (lag ∝ distance²) fits. Right: encounter-onset delay vs distance.',
            safe(P.fig_lag_distance, val.get('lag_distance', {}), val.get('onset'), val.get('onset_fit')), 'lag_distance')
    if 'dmd' in decs:
        add('DMD', 'Eigenvalues (grey = bootstrap), continuous spectrum, amplitudes for joint and per-epoch fits; '
            'rank chosen by held-out one-step prediction gain over persistence / AR(1).',
            safe(P.fig_dmd, d, decs['dmd'], val.get('dmd_sweep'), val.get('dmd_epochs')), 'dmd')
        add('DMD modes', 'Mode magnitude, phase and activity.', safe(P.fig_dmd_modes, d, decs['dmd']), 'dmd_modes')
    if 'cpca' in decs:
        add('Complex PCA: propagation', 'Amplitude (where) and lag (when) maps; phase vs A-P position with the '
            'circular-linear fit giving speed and direction (bootstrap CI over spatial blocks).',
            safe(P.fig_cpca, d, decs['cpca'], val.get('propagation', [])), 'cpca')
    if d.roi is not None:
        from .compare import roi_profile
        add('ROI loading profiles', 'Mean signed map value per anatomical ROI (normalized per component); '
            'used to compare components across worms.',
            safe(P.fig_roi_profiles, {n: roi_profile(d, dec) for n, dec in decs.items() if n in ('pca', 'ica')}),
            'roi_profiles')
    path = os.path.join(out, 'report.html')
    with open(path, 'w') as f:
        f.write(_html(res, sections))
    print(f'[report] -> {path}')
    return path


def _html(res, sections) -> str:
    s = res.summary
    rows = []

    def tr(k, v):
        rows.append(f'<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>')
    tr('voxels × fit frames', f"{s['data']['V']} × {s['data']['n_fit_rows']} (pre {s['data']['n_pre']}, post {s['data']['n_post']})")
    tr('rank', f"{s['rank']} — {s['rank_rule']}")
    tr('SVCA 95%-plateau rank', s.get('svca_plateau_rank'))
    tr('reliable dimensionality (+ = saturated at max_rank)', {k: f"{v}{'+' if s.get('svca_saturated', {}).get(k) else ''}"
                                                               for k, v in s['svca_reliable'].items()})
    tr('shared (reliable) variance fraction', {k: round(v, 3) for k, v in s.get('shared_variance_frac', {}).items()
                                               if v is not None})
    tr('parallel-analysis rank / participation ratio', f"{s['parallel_analysis_rank']} / {s['participation_ratio']:.1f}")
    tr('bi-CV R² at rank (joint/pre/post)', {k: round(v, 3) for k, v in s['cv_r2_at_rank'].items()})
    tr('noise ceiling', {k: round(v, 3) for k, v in s['noise_ceiling'].items()})
    tr('epoch capture at rank', {w: {e: round(v, 2) for e, v in x.items()} for w, x in s['epoch_capture_at_rank'].items()})
    for n, m in s['methods'].items():
        tr(f'{n}: VE total / pre / post', f"{m['ve_total']:.3f} / " + ' / '.join(f'{v:.3f}' for v in m['ve_epoch_total'].values()))
    if 'propagation' in s:
        tr('propagation (complex PCA)', '; '.join(f"mode {p['mode'] + 1}: {p['model']} {p['speed_um_s']:.2f} um/s "
                                                  f"[{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}], R={p['R']:.2f}, "
                                                  f"standing {p['standing_index']:.2f}, {p['direction']}"
                                                  for p in s['propagation']))
    if 'dmd' in s:
        tr('DMD', f"rank {s['dmd']['rank']}, prediction gain over baselines: {s['dmd']['any_prediction_gain']}")
    if 'lag_distance' in s:
        ld = s['lag_distance']
        tr('lag vs distance', f"wave R² {ld.get('wave_r2', float('nan')):.2f} (v={ld.get('wave_speed_um_s', float('nan')):.1f} um/s); "
                              f"diffusion R² {ld.get('diff_r2', float('nan')):.2f} (D={ld.get('apparent_D_um2_s', float('nan')):.0f} um²/s)")
    tr('flagged components', s['n_flagged'])
    flags = ''
    for name, fl in res.val['flags'].items():
        items = [f'<li>{html.escape(res.decs[name].labels[i])}: {html.escape("; ".join(f))}</li>' for i, f in enumerate(fl) if f]
        if items:
            flags += f'<p><b>{METHOD_LABELS.get(name, name)}</b></p><ul class="warn">{"".join(items)}</ul>'
    secs = ''.join(f'<h2>{html.escape(t)}</h2><p class="muted">{html.escape(c)}</p>' +
                   ''.join(f'<img src="data:image/png;base64,{im}"/>' for im in imgs) for t, c, imgs in sections)
    cfg = html.escape(res.cfg.dumps())
    log = html.escape('\n'.join(res.log))
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dimensionality reduction</title><style>{CSS}</style></head><body>
<h1>{html.escape(s['dataset'])} — dimensionality reduction ({html.escape(s['run'])})</h1>
<p class="muted">generated {datetime.now():%Y-%m-%d %H:%M} · scaling {s['data']['scaling']} · epoch balancing {s['data']['epoch_weighting']}</p>
<div class="card wrap"><table>{''.join(rows)}</table></div>
<div class="card">{flags or 'no components flagged'}</div>
{secs}
<h2>Configuration & log</h2><details><summary>config</summary><pre>{cfg}</pre></details>
<details><summary>log</summary><pre>{log}</pre></details>
</body></html>"""


def compare_html(res: dict, run: str, method: str) -> str:
    summ = res['summaries']
    table = summ.to_html(index=False, float_format=lambda x: f'{x:.3g}') if len(summ) else '<p>no runs found</p>'
    imgs = ''
    profs = res.get('profiles', {})
    if profs:
        fig = P.fig_roi_profiles({k: v.head(12) for k, v in profs.items()})
        imgs += f'<img src="data:image/png;base64,{_png(fig)}"/>'
    match = res.get('matches')
    mt = match.to_html(index=False, float_format=lambda x: f'{x:.2f}') if match is not None else ''
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dimensionality comparison</title><style>{CSS}</style></head><body>
<h1>Cross-dataset comparison — run '{html.escape(run)}', {html.escape(method)}</h1>
<h2>Summaries</h2><div class="wrap">{table}</div>
<h2>ROI loading profiles (first 12 components)</h2>{imgs}
<h2>Components matched to the first dataset (ROI-profile correlation)</h2><div class="wrap">{mt}</div>
</body></html>"""
