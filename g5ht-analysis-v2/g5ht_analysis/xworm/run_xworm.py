"""Results across worms on the common A-P axis and nerve-ring frame (notebook 26): who is in, every figure.

    g5ht-analysis xworm                              the worm table (decision, maps, encounter, used or not)
    g5ht-analysis xworm --stage figures              every figure -> figures/xworm/
    g5ht-analysis slurm xworm --stage extract --all-worms   GFP / RFP alone (cache/xworm/<worm>_chan.npz);
                                                     needed only for --signal gfp | rfp
    g5ht-analysis xworm --stage figures --groups g5ht gfp --baseline first

Nothing is cached: the bundle is read from the products and notebook 23's section caches in about half a minute
(about 2 GB of memory with the A-P x D-V maps: not on a login node).
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'extract': dict(array=True, cpus=2, mem='12G', time='0:30:00', worms='all',
                    doc='GFP and RFP alone on the three views: cache/xworm/<worm>_chan.npz (for load.signal)'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis xworm', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('status', 'extract', 'figures'), default='status')
    ap.add_argument('--signal', choices=('ratio', 'gfp', 'rfp'), help='load.signal')
    ap.add_argument('--force', action='store_true', help='extract: rebuild up-to-date files too')
    ap.add_argument('--groups', nargs='+', help='load.groups (default g5ht)')
    ap.add_argument('--worm', nargs='+', help='load.worms: exactly these worms')
    ap.add_argument('--baseline', choices=('quiet', 'first', 'product'), help='baseline.method')
    ap.add_argument('--scale', choices=('none', 'worm_amp'), help='scale.how')
    ap.add_argument('--no-beh', action='store_true', help='figures: skip the signal-vs-behaviour figures')
    return ap


def behaviour_figures(cfg) -> None:
    """Every figure of the signal-vs-behaviour sections (notebook 26, sections 11 - 13)."""
    import matplotlib.pyplot as plt
    from . import behavior as BH
    from . import behfig as BF
    Bh = BH.load(cfg)
    print(Bh['status'].to_string())
    if not Bh['recs']:
        return
    first = Bh['names'][0]
    BF.fig_beh_windows(Bh)
    BF.fig_beh_example(Bh, first)
    BF.fig_phase_curves(Bh)
    BF.fig_stages(Bh, first)
    BF.fig_common(Bh)
    BF.fig_phase_kymo(Bh)
    for col in cfg.beh.cols:
        BF.fig_phase_maps(Bh, col)
        BF.fig_xcorr(Bh, col)
        for stage in BH.STAGES:
            BF.fig_phase_worms(Bh, col, stage)
        plt.close('all')
    BF.fig_encode(Bh)
    BF.fig_rev_triggered(Bh)
    plt.close('all')
    from . import osc as OS
    from . import oscfig as OF
    for kind in OS.KINDS:                                   # section 14: the slow cycles themselves
        U = OS.units(Bh, kind)
        print(OS.summary(U).round(2).to_string())
        OF.fig_osc_example(U, first)
        OF.fig_osc_traces(U, first)
        OF.fig_osc_spectra(U)
        OF.fig_osc_profiles(U)
        OF.fig_osc_matrices(U)
        OF.fig_osc_delays(U)
        OF.fig_osc_distance(U)
        for key in ('plv', 'lag_s'):
            OF.fig_osc_worms(U, key)
        plt.close('all')
    Bc = OS.cycle_bundle(cfg)                               # section 15: single cycles, first vs later
    for place in ('head',):
        C = OS.cycles(Bc, place)
        OF.fig_cycle_traces(C)
        OF.fig_cycles(C)
    plt.close('all')


def main(argv=None) -> int:
    from . import data as XD
    from .config import Config
    args = build_parser().parse_args(argv)
    load = {k: tuple(v) for k, v in dict(groups=args.groups, worms=args.worm).items() if v}
    cfg = Config().with_(load=load, style=dict(save=True))
    if args.signal:
        cfg = cfg.with_(load=dict(signal=args.signal))
    if args.stage == 'extract':
        from ..common.registry import ALL
        from . import channels as CH
        for w in (args.worm or list(ALL)):
            CH.extract(w, cfg, force=args.force)
        return 0
    if args.baseline:
        cfg = cfg.with_(baseline=dict(method=args.baseline))
    if args.scale:
        cfg = cfg.with_(scale=dict(how=args.scale))
    tab = XD.table(cfg)
    print(tab.to_string() if len(tab) else 'no worm')
    if args.stage == 'figures':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from . import figures as F
        from . import latency as LT
        D = XD.load(cfg)
        if not D['names']:
            print('no worm to draw')
            return 1
        F.fig_coverage(D)
        F.fig_baseline(D)
        F.fig_filter(D)
        F.fig_absolute(D)
        for what in ('g', 'regions', 'zones', 'sect'):
            F.fig_traces(D, what)
        shift = F.onset_table(D)['t_on'].to_numpy()
        F.fig_latency_demo(cfg)
        F.fig_onset_gallery(D)
        F.fig_onset_summary(D)
        for what in ('ap', 'ang', 'rad'):
            F.fig_kymo_grid(D, what)
            F.fig_kymo_mean(D, what)
            A = LT.run(D, what)
            F.fig_latency_check(D, A)
            F.fig_latency_profiles(D, A)
            F.fig_relative(D, A, shift)
            plt.close('all')
        for what in ('apdv', 'sec', 'polar'):
            F.fig_windows(D, what)
            F.fig_windows_grid(D, what)
            A = LT.run(D, what)
            F.fig_latency_maps(D, A)
            F.fig_relative(D, A, shift)
            plt.close('all')
        F.fig_realigned(D, shift, 'ap')
        F.fig_realigned(D, shift, 'ang')
        if not args.no_beh:
            behaviour_figures(cfg)
        from ..common.paths import fig_dir
        print(f'figures -> {fig_dir(XD.STUDY)}')
    return 0
