"""The preprocess SNR map, studied (notebook 14): one per-voxel cache per worm.

    g5ht-analysis snr --stage cache --worm worm001      -> cache/snr/worm001.npz
    g5ht-analysis slurm snr --stage cache --all-worms   (one task per worm)
    g5ht-analysis snr --stage movie --worm worm001 [--win-s 60 --stride 3]   windowed-snr maps + mp4 (movies/snr/)
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'cache': dict(array=True, cpus=4, mem='16G', time='1:00:00', worms='all',
                  doc='per-voxel snr decomposition (halves, pre/post, timescales, regressor R², speed coupling)'),
    'movie': dict(array=True, cpus=4, mem='16G', time='1:00:00', worms='all',
                  doc='sliding-window snr maps (cache/snr/movie_*.npz) and the mp4 (movies/snr/)'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis snr', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('cache', 'movie'), default='cache')
    ap.add_argument('--win-s', type=float, default=60.0, help='movie: sliding-window length (s)')
    ap.add_argument('--stride', type=int, default=3, help='movie: frames between window centres')
    ap.add_argument('--force', action='store_true', help='movie: rebuild the windowed maps')
    ap.add_argument('--worm', nargs='+', help='worm name(s); default every registry worm')
    return ap


def main(argv=None) -> int:
    from ..common.registry import ALL
    from . import snr

    args = build_parser().parse_args(argv)
    for n in (args.worm or list(ALL)):
        if args.stage == 'cache':
            snr.build(n)
        else:
            import matplotlib
            matplotlib.use('Agg')
            from . import snr_movie as SM
            SM.render(SM.windowed(n, win_s=args.win_s, stride=args.stride, force=args.force))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
