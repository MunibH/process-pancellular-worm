"""Regenerate the saved figure sets.

    g5ht-analysis figures --which presentation     # figures/presentation/NN_*.{png,pdf}  (reversal story; needs cache/rev_glm)
    g5ht-analysis figures --which story            # figures/story/NN_*.{png,svg}          (artifacts.story.make_all)
    g5ht-analysis figures --which all
"""
from __future__ import annotations

import argparse
import warnings


def presentation_figures(out_dir: str = None, log=print) -> list:
    """The presentation loop of the old make_presentation_figures.py; same file names (01_input_output_worm001 ...
    13_state_switches_<worm>). Returns the names written."""
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np

    from .common.prepare import load_all
    from .common.style import savefig
    from .reversals import figures as pf
    from .reversals import rev_glm as rg
    from .spatial import spatiotemporal as st

    warnings.simplefilter('ignore')
    pf.set_style()
    preps = st.prepare(load_all()); seps = {n: st.separability(preps[n]['K_fluc']) for n in preps}
    out = rg.load(list(preps)); tab = rg.table(out)
    revs = {n: rg.label_reverse(preps[n]['T']['velocity'].to_numpy(float), preps[n]['dt']) for n in preps}
    sens = [n for n in preps if preps[n]['group'] == 'g5ht']; gfp = [n for n in preps if preps[n]['group'] == 'gfp']
    figs = [
        ('01_input_output_worm001', lambda: pf.fig_input_output(preps['worm001'], revs['worm001'])),
        ('02_input_output_worm009', lambda: pf.fig_input_output(preps['worm009'], revs['worm009'])),
        ('03_level_vs_pattern_worm001', lambda: pf.fig_level_vs_pattern(preps['worm001'], seps['worm001'])),
        ('04_reversal_labels', lambda: pf.fig_reversal_labels(preps, revs)),
        ('05_reversal_triggered_kymographs', lambda: pf.fig_triggered_kymographs(preps, revs)),
        ('06_reversal_triggered_level', lambda: pf.fig_triggered_level(preps, revs, seps)),
        ('07_hazard_vs_level_change', lambda: pf.fig_hazard(out)),
        ('08_drops_vs_reversals', lambda: pf.fig_drops_vs_reversals(out)),
        ('09_predictions_sensor_around', lambda: pf.fig_predictions(out, sens, 'around', 'sensor worms: cross-validated P(reverse), signal −28 … +30 s around the frame')),
        ('10_predictions_gfp_around', lambda: pf.fig_predictions(out, gfp, 'around', 'GFP controls: cross-validated P(reverse), signal −28 … +30 s around the frame')),
        ('11_predictions_sensor_causal', lambda: pf.fig_predictions(out, sens, 'causal', 'sensor worms: cross-validated P(reverse), signal 0–60 s before the frame')),
        ('12_auc_summary', lambda: pf.fig_auc_summary(tab)),
    ] + [(f'13_state_switches_{n}', (lambda n=n: pf.fig_state_switches(out, n, 'around')))
         for n in sens + gfp if n in out and any(np.isfinite(r.get('auc_cv', np.nan)) for r in out[n]['rows'])]
    names = []
    for name, make in figs:
        fig = make()
        if out_dir:
            import os
            fig.savefig(os.path.join(out_dir, name + '.png'), dpi=200, bbox_inches='tight')
            fig.savefig(os.path.join(out_dir, name + '.pdf'), bbox_inches='tight')
        else:
            savefig(fig, name, 'presentation', formats=('png', 'pdf'), dpi=200)
        matplotlib.pyplot.close(fig)
        log(f'saved {name}')
        names.append(name)
    return names


def story_figures(log=print) -> list:
    try:
        from .artifacts import story
    except ImportError as e:
        raise SystemExit(f'the artifacts story module is not available ({e}); story figures skipped')
    return story.make_all(log=log)


def build_parser():
    p = argparse.ArgumentParser(prog='g5ht-analysis figures', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--which', choices=('presentation', 'story', 'all'), default='all')
    p.add_argument('--out-dir', default=None, help='write the presentation set here instead of figures/presentation')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.which in ('presentation', 'all'):
        presentation_figures(args.out_dir)
    if args.which in ('story', 'all'):
        story_figures()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
