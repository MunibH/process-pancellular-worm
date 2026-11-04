#!/usr/bin/env python
"""Render the presentation figures to figures/presentation/ (PNG + PDF). Needs rev_glm_cache (run_rev_glm.py)."""
import os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'notebooks'))
warnings.simplefilter('ignore')
import matplotlib; matplotlib.use('Agg')
import numpy as np
import norm_decode as nd, spatiotemporal as st, rev_glm as rg, pres_figures as pf  # noqa: E402

OUT = os.path.join(HERE, 'figures', 'presentation')
os.makedirs(OUT, exist_ok=True)
pf.set_style()
preps = st.prepare(nd.load_all()); seps = {n: st.separability(preps[n]['K_fluc']) for n in preps}
out = rg.load(list(preps)); tab = rg.table(out)
revs = {n: rg.label_reverse(preps[n]['T']['velocity'].to_numpy(float), preps[n]['dt']) for n in preps}
sens = [n for n in preps if preps[n]['group'] == 'g5ht']; gfp = [n for n in preps if preps[n]['group'] == 'gfp']

figs = [
    ('01_input_output_worm001', pf.fig_input_output(preps['worm001'], revs['worm001'])),
    ('02_input_output_worm009', pf.fig_input_output(preps['worm009'], revs['worm009'])),
    ('03_level_vs_pattern_worm001', pf.fig_level_vs_pattern(preps['worm001'], seps['worm001'])),
    ('04_reversal_labels', pf.fig_reversal_labels(preps, revs)),
    ('05_reversal_triggered_kymographs', pf.fig_triggered_kymographs(preps, revs)),
    ('06_reversal_triggered_level', pf.fig_triggered_level(preps, revs, seps)),
    ('07_hazard_vs_level_change', pf.fig_hazard(out)),
    ('08_drops_vs_reversals', pf.fig_drops_vs_reversals(out)),
    ('09_predictions_sensor_around', pf.fig_predictions(out, sens, 'around', 'sensor worms: cross-validated P(reverse), signal −28 … +30 s around the frame')),
    ('10_predictions_gfp_around', pf.fig_predictions(out, gfp, 'around', 'GFP controls: cross-validated P(reverse), signal −28 … +30 s around the frame')),
    ('11_predictions_sensor_causal', pf.fig_predictions(out, sens, 'causal', 'sensor worms: cross-validated P(reverse), signal 0–60 s before the frame')),
    ('12_auc_summary', pf.fig_auc_summary(tab)),
] + [(f'13_state_switches_{n}', pf.fig_state_switches(out, n, 'around')) for n in sens + gfp if n in out and any(np.isfinite(r.get('auc_cv', np.nan)) for r in out[n]['rows'])]
for name, fig in figs:
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=200, bbox_inches='tight')
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    print('saved', name)
