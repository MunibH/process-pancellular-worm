"""Nose bending (notebook 18): 20 Hz nose angle, amplitude and frequency for one or more worms; figures; movies.

    g5ht-analysis nose --worm worm001                              compute -> cache/nose/worm001.npz + summary
    g5ht-analysis nose --stage figures --worm worm001              + the standard figures (figures/nose/)
    g5ht-analysis nose --stage movie --worm worm001 --t0 100 --t1 130 [--step 2]    movies/nose/...mp4

Needs cache/kinematics/<worm>.npz (``g5ht-analysis slurm kinematics --stage extract``) and the worm cache. Everything
here is light (seconds per worm; a movie ~6 frames/s), so there are no Slurm stages.
"""
from __future__ import annotations

import argparse

SLURM_STAGES: dict = {}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis nose', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('compute', 'figures', 'movie'), default='compute')
    ap.add_argument('--worm', nargs='+', default=['worm001'])
    ap.add_argument('--vertex-um', type=float, help='nose.vertex_um (default 40)')
    ap.add_argument('--back-um', type=float, help='nose.back_um (default 80)')
    ap.add_argument('--fit', choices=('chord', 'line'), help='nose.fit')
    ap.add_argument('--t0', type=float, help='movie start, s from the encounter')
    ap.add_argument('--t1', type=float, help='movie end')
    ap.add_argument('--step', type=int, default=1, help='movie: every step-th 20 Hz frame')
    ap.add_argument('--speedup', type=float, default=1.0)
    return ap


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use('Agg')
    from . import data as ND, figures as F, movies as MV
    from .config import Config
    args = build_parser().parse_args(argv)
    over = {k: v for k, v in dict(vertex_um=args.vertex_um, back_um=args.back_um, fit=args.fit).items()
            if v is not None}
    for w in args.worm:
        cfg = Config().with_(load=dict(worm=w), nose=over, movie=dict(step=args.step, speedup=args.speedup),
                             style=dict(save=True))
        d = ND.load(cfg)
        nm, kin = d.extra['nose'], d.extra['kin']
        print(f'[nose] {w}\n{nm.describe().to_string()}')
        print(f'[nose] wrote {ND.save(nm)}')
        if args.stage == 'figures':
            import matplotlib.pyplot as plt
            F.timeseries(d, nm, cfg)
            F.spectrogram(nm, cfg)
            F.distributions(nm, d, cfg)
            F.method_check(nm, cfg)
            if len(d.rev_onsets):
                F.triggered(nm, d, cfg, d.t[d.rev_onsets])
            F.frame_strip(kin, nm, F.pick_extremes(nm, d.t[0], d.t[-1]), cfg, ncol=3)
            plt.close('all')
            print(f'[nose] figures in figures/nose/')
        if args.stage == 'movie':
            if args.t0 is None or args.t1 is None:
                raise SystemExit('--stage movie needs --t0 and --t1')
            print(f'[nose] wrote {MV.nose_movie(d, cfg, args.t0, args.t1)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
