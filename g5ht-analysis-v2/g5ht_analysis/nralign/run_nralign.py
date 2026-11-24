"""Nerve-ring cross-section on a common frame (notebook 23): status, the signal extraction, the figures.

    g5ht-analysis nralign                                    which worms have a band / ring / signal cache
    g5ht-analysis slurm nralign --stage extract --all-worms  cut the signal sections (one Slurm task per worm)
    g5ht-analysis nralign --stage extract --worm worm001     the same for one worm, here (reads ~2 GB: not on a
                                                             login node)
    g5ht-analysis nralign --stage figures [--project max]    every figure -> figures/nralign/

The bands and rings themselves are placed by hand in the notebook (``tool.nr_align_tool``). ``extract`` skips worms
whose cache is already cut from their current band (``--force`` rebuilds).
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'extract': dict(array=True, cpus=2, mem='12G', time='0:30:00', worms='all',
                    doc='signal sections of the nerve-ring band: cache/nralign/<worm>_xsec.npz'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis nralign', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('status', 'extract', 'figures'), default='status')
    ap.add_argument('--worm', nargs='+', help='worms to use (default: all of worms.csv)')
    ap.add_argument('--reference', help='load.reference (default worm001)')
    ap.add_argument('--project', choices=('mean', 'max'), help='signal.project')
    ap.add_argument('--scale', choices=('none', 'worm_sd'), help='signal.scale')
    ap.add_argument('--landmark-dir', help='load.landmark_dir (default: each dataset folder)')
    ap.add_argument('--cache-dir', help='load.cache_dir (default: cache/nralign)')
    ap.add_argument('--force', action='store_true', help='extract: rebuild up-to-date caches too')
    return ap


def main(argv=None) -> int:
    from . import data as ND
    from .config import Config
    args = build_parser().parse_args(argv)
    load = {k: v for k, v in dict(reference=args.reference, landmark_dir=args.landmark_dir,
                                  cache_dir=args.cache_dir).items() if v}
    sig = {k: v for k, v in dict(project=args.project, scale=args.scale).items() if v}
    cfg = Config().with_(load={**load, 'recompute': args.force}, signal=sig, style=dict(save=True))
    if args.stage == 'extract':
        from ..common.registry import ALL
        for w in (args.worm or list(ALL)):
            ND.extract(w, cfg)
        return 0
    cfg = cfg.with_(load=dict(worms=tuple(args.worm or ())))
    print(ND.status(cfg).drop(columns=['file', 'labeled_at']).to_string())
    if args.stage == 'figures':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from . import figures as F
        maps = ND.load_maps(cfg)
        A, S = F.anatomy(cfg, maps), ND.stack(cfg, maps)
        for fn in (F.fig_bands, F.fig_sections, F.fig_ring_geometry, F.fig_anatomy_mean):
            fn(A, cfg)
        for which in ('pre', 'post', 'diff'):
            F.fig_signal_maps(S, cfg, which)
        for fn in (F.fig_signal_mean, F.fig_radial_profiles, F.fig_zone_traces):
            fn(S, cfg)
        for axis in ('radial', 'angular'):
            F.fig_polar_kymo(S, cfg, axis)
        F.fig_similarity(A, S, cfg)
        plt.close('all')
        print('[nralign] figures in figures/nralign/')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
