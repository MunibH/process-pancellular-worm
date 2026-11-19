"""Rise / fall tables (and optionally figures) of the 1-D global signal without the notebook (notebook 15).

    g5ht-analysis global1d --worm worm001                          -> cache/global1d/worm001_zigzag.csv (+ summary)
    g5ht-analysis global1d --all-worms --preset decay_compare --units z_pooled --signal m0
    g5ht-analysis global1d --worm worm001 --set detect.smooth_s=10 detect.prominence=0.75 --figures
    g5ht-analysis global1d --all-worms --pooled                    -> cache/global1d/pooled_<method>.csv (every worm's events)

Seconds per worm on the worm caches; fine on a login node without --sweep / --robustness (those take ~1 min each).
``--set section.field=value`` overrides any ``global1d.config.Config`` field (values parsed as Python literals).
"""
from __future__ import annotations

import argparse
import ast
import os

SLURM_STAGES = {
    'events': dict(array=True, cpus=2, mem='4G', time='0:30:00', worms='all',
                   doc='rise / fall tables (+ figures with --figures) per worm -> cache/global1d/'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis global1d', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('events',), default='events')
    ap.add_argument('--worm', nargs='+', help='worm name(s)')
    ap.add_argument('--all-worms', action='store_true', help='every worm with a cache/worms/<worm>.npz')
    ap.add_argument('--preset', help='a config.PRESETS name (detect section): ' + ', '.join(
        ['signal_behavior', 'decay_compare', 'zigzag', 'derivative']))
    ap.add_argument('--units', help="raw | z_worm | z_pooled | snr_noise")
    ap.add_argument('--signal', help="S | m0 | (recording source) a traces() column")
    ap.add_argument('--source', help='cache | recording')
    ap.add_argument('--set', nargs='+', default=[], metavar='SEC.FIELD=VALUE', help='override any Config field')
    ap.add_argument('--figures', action='store_true', help='also save trace / gallery / aligned / metrics figures')
    ap.add_argument('--sweep', action='store_true', help='also save the smoothing × prominence sweep table')
    ap.add_argument('--robustness', action='store_true', help='also save per-event robustness')
    ap.add_argument('--pooled', action='store_true', help='also write one table of every processed worm')
    ap.add_argument('--out', help='output directory (default cache/global1d)')
    return ap


def make_config(args):
    from .config import PRESETS, Config
    cfg = Config()
    if args.preset:
        cfg = cfg.with_(detect=PRESETS[args.preset])
    ld = {k: v for k, v in (('units', args.units), ('signal', args.signal), ('source', args.source)) if v}
    if ld:
        cfg = cfg.with_(load=ld)
    for kv in args.set:
        key, val = kv.split('=', 1)
        sec, name = key.split('.', 1)
        try:
            val = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            pass
        cfg = cfg.with_(**{sec: {name: val}})
    return cfg


def run_one(name: str, cfg, out: str, figures: bool = False, sweep: bool = False, robustness: bool = False):
    import pandas as pd
    from . import data as Dm, excursions as X, validation as V
    cfg = cfg.with_(load=dict(worm=name))
    d = Dm.load(cfg)
    det, ev = X.run(d)
    tag = f'{name}_{cfg.detect.method}'
    ev.assign(worm=name, group=d.group, units=d.units, signal=d.signal).to_csv(os.path.join(out, f'{tag}.csv'), index=False)
    X.summary(ev, cfg.metrics).to_csv(os.path.join(out, f'{tag}_summary.csv'))
    if sweep:
        V.sweep(d).to_csv(os.path.join(out, f'{tag}_sweep.csv'), index=False)
    if robustness:
        V.robustness(d, X.kept(ev, cfg.metrics)).to_csv(os.path.join(out, f'{tag}_robustness.csv'), index=False)
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from . import figures as F
        c = cfg.with_(style=dict(save=True))
        F.apply_style(c)
        F.trace(d, det, ev, c)
        for kind in X.KINDS:
            F.gallery(d, det, ev, c, kind)
            F.aligned(d, det, ev, c, kind)
        F.metrics(ev, c, d)
        plt.close('all')
    n = ev.kind.value_counts()
    print(f"[global1d] {name}: {n.get('rise', 0)} rises, {n.get('fall', 0)} falls "
          f"({len(X.kept(ev, cfg.metrics))} kept) -> {out}/{tag}.csv")
    return ev.assign(worm=name, group=d.group)


def main(argv=None) -> int:
    import pandas as pd
    from ..common.paths import cache_dir
    from . import data as Dm
    args = build_parser().parse_args(argv)
    cfg = make_config(args)
    names = args.worm or (Dm.available(cfg.load.source) if args.all_worms else [cfg.load.worm])
    out = args.out or cache_dir('global1d')
    os.makedirs(out, exist_ok=True)
    evs = []
    for n in names:
        try:
            evs.append(run_one(n, cfg, out, args.figures, args.sweep, args.robustness))
        except FileNotFoundError as e:
            print(f'[global1d] {n}: skipped ({e})')
    if args.pooled and evs:
        f = os.path.join(out, f'pooled_{cfg.detect.method}.csv')
        pd.concat(evs, ignore_index=True).to_csv(f, index=False)
        print(f'[global1d] pooled table -> {f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
