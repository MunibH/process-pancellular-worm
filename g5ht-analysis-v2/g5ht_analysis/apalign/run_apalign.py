"""Common A-P axis across worms (notebook 22): landmark status and the validation figures.

    g5ht-analysis apalign                          which worms are labelled (landmark files)
    g5ht-analysis apalign --stage figures          the validation figures -> figures/apalign/
    g5ht-analysis apalign --stage figures --scale worm_sd --landmark-dir /some/trial/folder

The landmarks themselves are placed by hand in the notebook (``tool.ap_align_tool``). Everything here is light
(one small array per worm), so there are no Slurm stages.
"""
from __future__ import annotations

import argparse

SLURM_STAGES: dict = {}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis apalign', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('status', 'figures'), default='status')
    ap.add_argument('--worm', nargs='+', help='worms to use (default: all of worms.csv)')
    ap.add_argument('--reference', help='load.reference (default worm001)')
    ap.add_argument('--scale', choices=('none', 'worm_sd', 'demean'), help='kymo.scale')
    ap.add_argument('--landmark-dir', help='load.landmark_dir (default: each dataset folder)')
    return ap


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use('Agg')
    from . import data as AD, figures as F
    from .config import Config
    args = build_parser().parse_args(argv)
    load = {k: v for k, v in dict(worms=tuple(args.worm or ()), reference=args.reference,
                                  landmark_dir=args.landmark_dir).items() if v}
    cfg = Config().with_(load=load, kymo=dict(scale=args.scale) if args.scale else {}, style=dict(save=True))
    print(AD.status(cfg).drop(columns=['file', 'labeled_at']).to_string())
    if args.stage == 'figures':
        import matplotlib.pyplot as plt
        maps = AD.load_maps(cfg)
        A, S = F.anatomy(cfg, maps), AD.stack(cfg, maps)
        for fn in (F.fig_images, F.fig_landmarks, F.fig_rfp_profiles, F.fig_leave_one_out):
            fn(A, cfg)
        for fn in (F.fig_kymo_grid, F.fig_mean_kymo, F.fig_mean_profiles):
            fn(S, cfg)
        F.fig_similarity(A, S, cfg)
        plt.close('all')
        print('[apalign] figures in figures/apalign/')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
