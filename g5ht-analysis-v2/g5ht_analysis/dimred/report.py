"""Figures + self-contained HTML report for a dimensionality-reduction run (and cross-dataset page)."""
from __future__ import annotations

import base64
import html
import io as _io
import os
from datetime import datetime
from types import SimpleNamespace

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


def _window_sections(res_w, fdir, prefix, add, safe, d_inputs=None):
    """Sections for one window result (or the residual variant)."""
    d, val, decs = res_w.d, res_w.val, res_w.decs
    add('Dimensionality', 'Left: PCA eigen-spectrum vs a within-epoch circular-shift null (conservative for slow/'
        'oscillatory signals). Middle: SVCA reliable variance on held-out time with spatially split voxels (primary '
        'rank criterion; short epochs are capped, see the table). Right: bi-cross-validated reconstruction vs rank.',
        safe(P.fig_dimensionality, val['null'], val['svca'], val['cv'], val['rank']), f'{prefix}dimensionality')
    if 'epoch_capture' in val:
        add('Epoch capture', 'How much of each epoch\'s held-out structure a joint subspace captures relative to a '
            'subspace fitted on that epoch alone (1 = nothing lost), for each epoch-balancing strategy.',
            safe(P.fig_epoch_capture, val['epoch_capture']), f'{prefix}epoch_capture')
    for name in ('pca', 'ica', 'nmf'):
        if name in decs:
            add(f'{METHOD_LABELS[name]}: components', 'Time course (black = encounter, red = bad frames, orange = speed), '
                'power spectrum, top/side signed projections over the RFP anatomy, ROI loading, statistics and flags.',
                safe(P.fig_gallery, d, decs[name], None, val['reliability'].get(name), val['flags'].get(name), 'speed'),
                f'{prefix}{name}_gallery')
            if name == 'nmf':
                add('NMF overview', 'All non-negative maps in one colour-coded view, their activations, and the '
                    'split-half reproducibility used to choose K.', safe(P.fig_nmf_overview, d, decs['nmf'], val.get('nmf_sweep')),
                    f'{prefix}nmf_overview')
            add(f'{METHOD_LABELS[name]}: reliability', 'Split-half (alternating time blocks) and block-bootstrap '
                'reproducibility; principal angles between split-half subspaces.',
                safe(P.fig_reliability, decs[name], val['reliability'].get(name, {})), f'{prefix}{name}_reliability')
            sc = val['screens'][name]
            add(f'{METHOD_LABELS[name]}: artifact screens', 'Correlation with preprocessing QC traces, edge dominance, '
                'similarity to the noise map, slow-drift power.', safe(P.fig_qc, decs[name], sc['qc'], sc['spatial'],
                                                                       sc['spectral']), f'{prefix}{name}_screens')
    if 'pca' in decs:
        from .validation import bicv_r2
        try:
            r2, r2v = bicv_r2(d, decs['pca'].spatial_scaled, d.fit_rows & d.test_ok)
            add('Where the components explain variance', f'Per-voxel bi-cross-validated R² of the PCA subspace '
                f'(overall {r2:.2f}).', safe(P.fig_r2_map, d, r2v), f'{prefix}r2_map')
        except Exception as e:  # noqa: BLE001
            print(f'[report] r2 map failed: {e}')
        add('State space', 'Trajectory in the first PCs coloured by time from the encounter.',
            safe(P.fig_state_space, d, decs['pca']), f'{prefix}state_space')
    for pname in ('parcels', 'parcels_fixed'):
        if pname in decs:
            add('Parcellation' + (' (fixed K fallback)' if pname == 'parcels_fixed' else ''),
                'Contiguous parcels (Ward with grid connectivity on the PCA-denoised embedding); K = finest '
                'parcellation that is split-half reproducible and predicts held-out voxels as well as any K.',
                safe(P.fig_parcels, d, decs[pname], val.get('parcel_sweep') if pname == 'parcels' else None), f'{prefix}{pname}')
    if 'lag_distance' in val:
        add('Spatiotemporal spread', 'Left: lag of peak cross-correlation between nearby parcels vs A-P separation with '
            'wave (lag ∝ distance) and diffusion (lag ∝ distance²) fits. Right: encounter-onset delay vs distance.',
            safe(P.fig_lag_distance, val.get('lag_distance', {}), val.get('onset'), val.get('onset_fit')), f'{prefix}lag_distance')
    if 'dmd' in decs:
        add('DMD', 'Eigenvalues (grey = bootstrap), continuous spectrum, amplitudes for joint and per-epoch fits; '
            'rank chosen by held-out 5-s-ahead prediction gain over persistence / AR(1).',
            safe(P.fig_dmd, d, decs['dmd'], val.get('dmd_sweep'), val.get('dmd_epochs')), f'{prefix}dmd')
        add('DMD modes', 'Mode magnitude, phase and activity.', safe(P.fig_dmd_modes, d, decs['dmd']), f'{prefix}dmd_modes')
    if 'cpca' in decs:
        add('Complex PCA: propagation', 'Amplitude (where) and lag (when) maps; phase vs A-P position with the '
            'circular-linear fit giving speed and direction (bootstrap CI over spatial blocks).',
            safe(P.fig_cpca, d, decs['cpca'], val.get('propagation', [])), f'{prefix}cpca')
    if d.roi is not None:
        from .compare import roi_profile
        add('ROI loading profiles', 'Mean signed map value per anatomical ROI (normalized per component); '
            'used to compare components across worms.',
            safe(P.fig_roi_profiles, {n: roi_profile(d, dec) for n, dec in decs.items() if n in ('pca', 'ica', 'nmf')}),
            f'{prefix}roi_profiles')


def make_report(res) -> str:
    d, out = res.d, res.out
    fdir = os.path.join(out, 'figures')
    os.makedirs(fdir, exist_ok=True)
    sections = []      # (title, caption, imgs, group)
    group = ['overview']

    def add(title, caption, figs, key):
        figs = figs if isinstance(figs, list) else [figs]
        imgs = []
        for i, f in enumerate(figs):
            try:
                imgs.append(_png(f, os.path.join(fdir, f'{key}{"_" + str(i) if len(figs) > 1 else ""}.png')))
            except Exception as e:  # noqa: BLE001
                print(f'[report] {key} failed: {e}')
        sections.append((title, caption, imgs, group[0]))

    def safe(fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            print(f'[report] {getattr(fn, "__name__", fn)} failed: {type(e).__name__}: {e}')
            return []

    # ---- overview
    if getattr(res, 'inputs', None):
        add('Voxels entering the decomposition', 'Preprocessing SNR and local-coherence maps of the valid voxels '
            '(signal-based exclusions already applied by the preprocess mask).',
            safe(P.fig_snr_coherence, res.inputs, d), 'snr_coherence')
    if getattr(res, 'sweep', None):
        add('Spatial-scale sweep', 'Split-half reproducibility of the leading PCs and of a 25-parcel Ward '
            'parcellation, SVCA shared variance and voxel count vs the Gaussian smoothing sigma. The smallest sigma '
            'within 5% of the best reproducibility is used for everything below.', safe(P.fig_scale_sweep, res.sweep),
            'scale_sweep')
    top = res.results['all']
    if 'coding' in top.decs:
        add('Encounter coding directions', 'Per-voxel mean differences (noise-scaled) between the approach window and '
            'the baseline, and between the first seconds on food and the baseline; the whole recording projected on '
            'each unit direction, with speed/pumping overlaid; split-half reliability and a label-shuffle null.',
            safe(P.fig_coding, d, top.decs['coding']), 'coding')
    if 'global' in top.decs:
        rs = top.summary.get('global', {}).get('residual')
        add('Global signal and residual', 'The population (weighted mean) dR/R0 against behaviour, and how much of '
            'the residual each method explains once the global signal is regressed out of every voxel.',
            safe(P.fig_global_residual, d, top.decs['global'], rs), 'global_residual')
    # ---- windows
    for w, r in res.results.items():
        group[0] = w
        _window_sections(r, fdir, f'{w}_', add, safe)
        if getattr(r, 'resid', None):
            group[0] = f'{w}/residual'
            rr = SimpleNamespace(d=r.resid['d'], val=r.resid['val'], decs=r.resid['decs'])
            _window_sections(rr, fdir, f'{w}_residual_', add, safe)
    path = os.path.join(out, 'report.html')
    with open(path, 'w') as f:
        f.write(_html(res, sections))
    print(f'[report] -> {path}')
    return path


def _window_table(s: dict) -> str:
    rows = []

    def tr(k, v):
        rows.append(f'<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>')
    tr('voxels × fit frames', f"{s['data']['V']} × {s['data']['n_fit_rows']} (pre {s['data']['n_pre']}, post {s['data']['n_post']})")
    tr('rank', f"{s['rank']} — {s['rank_rule']}")
    er = s.get('epoch_rank') or {}
    if er:
        tr('epoch ranks (SVCA → used)', {e: f"{r.get('svca')} → {r.get('rank')}{'' if r.get('trusted') else ' (capped, %.0f s)' % r.get('seconds', 0)}"
                                         for e, r in er.items()})
    tr('SVCA 95%-plateau rank', s.get('svca_plateau_rank'))
    tr('reliable dimensionality (+ = saturated at max_rank)', {k: f"{v}{'+' if s.get('svca_saturated', {}).get(k) else ''}"
                                                               for k, v in s['svca_reliable'].items()})
    tr('shared (reliable) variance fraction', {k: round(v, 3) for k, v in s.get('shared_variance_frac', {}).items()
                                               if v is not None})
    tr('parallel-analysis rank / participation ratio', f"{s['parallel_analysis_rank']} / {s['participation_ratio']:.1f}")
    tr('bi-CV R² at rank (joint/pre/post)', {k: round(v, 3) for k, v in s['cv_r2_at_rank'].items()})
    tr('noise ceiling', {k: round(v, 3) for k, v in s['noise_ceiling'].items() if v is not None})
    if 'epoch_capture_at_rank' in s:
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
    if 'n_parcels' in s:
        tr('parcels', f"K={s['n_parcels']}, split-half ARI {s['parcel_split_half_ari']:.2f}, reproducible={s.get('parcels_reproducible')}")
    if 'n_nmf' in s:
        tr('NMF', f"K={s['n_nmf']}, split-half r {s['nmf_split_half_r']:.2f}")
    elif s.get('nmf'):
        tr('NMF', s['nmf'])
    if s.get('coding'):
        c = s['coding']
        tr('coding directions', f"angle pre/post {c['angle_deg']:.0f}°; split-half r {[round(v, 2) for v in c['split_half_r']]}; "
                                f"p(null) {[round(v, 3) for v in c['p_null']]}")
    if s.get('global'):
        g = s['global']
        tr('global signal', f"VE {g['ve_total']:.3f}; residual VE " + ', '.join(f'{n} {v:.3f}' for n, v in g['residual'].items()))
    tr('flagged components', s['n_flagged'])
    if s.get('n_posture_coupled'):
        tr('posture-coupled components (shown, not counted as artifact)', s['n_posture_coupled'])
    if s.get('posture_verdicts'):
        tr('posture verdicts (GFP-control artifact model)', s['posture_verdicts'])
    return f'<table>{"".join(rows)}</table>'


def _html(res, sections) -> str:
    s = res.summary
    dat = s['data']
    head = (f"{dat['V']} voxels after {dat['smooth_um']:g} um smoothing / pool {tuple(dat['pool'])} · "
            f"scaling {dat['scaling']} · epoch balancing {dat['epoch_weighting']}"
            + (f" · detrended ({dat['detrend_s']:g} s)" if dat.get('detrend_s') else ''))
    tables = ''
    for w, sw in s['windows'].items():
        tables += f'<details {"open" if w == "all" else ""}><summary><b>window: {html.escape(w)}</b> ' \
                  f'({sw["data"]["n_fit_rows"]} frames, rank {sw["rank"]})</summary>{_window_table(sw)}</details>'
    flags = ''
    for w, r in res.results.items():
        for name, fl in r.val['flags'].items():
            items = [f'<li>{html.escape(r.decs[name].labels[i])}: {html.escape("; ".join(f))}</li>' for i, f in enumerate(fl) if f]
            if items:
                flags += f'<p><b>{html.escape(w)} / {METHOD_LABELS.get(name, name)}</b></p><ul class="warn">{"".join(items)}</ul>'
        for name, fl in r.val.get('flags_posture', {}).items():
            verd = (r.val.get('posture_verdict') or {}).get(name)
            def _v(i):
                if not verd:
                    return ''
                from .posture_verdict import verdict_text
                return ' → <b>' + html.escape(verdict_text(verd[i])) + '</b>'
            items = [f'<li>{html.escape(r.decs[name].labels[i])}: {html.escape("; ".join(f))}{_v(i)}</li>' for i, f in enumerate(fl) if f]
            if items:
                note = ('verdict from the GFP-control artifact model, see posture_excess.npz' if verd
                        else 'biology or deformation; not counted as artifact; no control model available')
                flags += (f'<p><b>{html.escape(w)} / {METHOD_LABELS.get(name, name)} — posture-coupled</b> '
                          f'<span class="muted">({note})</span></p><ul>{"".join(items)}</ul>')
    groups = []
    for t, c, imgs, g in sections:
        if not groups or groups[-1][0] != g:
            groups.append((g, []))
        groups[-1][1].append((t, c, imgs))
    secs = ''
    for g, items in groups:
        secs += f'<h1 class="grp">{html.escape(g)}</h1>' if g != 'overview' else ''
        secs += ''.join(f'<h2>{html.escape(t)}</h2><p class="muted">{html.escape(c)}</p>' +
                        ''.join(f'<img src="data:image/png;base64,{im}"/>' for im in imgs) for t, c, imgs in items)
    cfg = html.escape(res.cfg.dumps())
    log = html.escape('\n'.join(res.log))
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dimensionality reduction</title><style>{CSS} h1.grp {{ font-size:18px; margin-top:36px; padding-top:10px; border-top:3px solid var(--line); }}</style></head><body>
<h1>{html.escape(s['dataset'])} — dimensionality reduction ({html.escape(s['run'])})</h1>
<p class="muted">generated {datetime.now():%Y-%m-%d %H:%M} · {html.escape(head)}</p>
<div class="card wrap">{tables}</div>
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
