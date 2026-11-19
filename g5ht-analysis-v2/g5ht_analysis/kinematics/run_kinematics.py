"""20 Hz NIR kinematics caches and the pooled eigenworm basis (notebook 16).

    g5ht-analysis slurm kinematics --chain                       extract (array, every worm) -> basis (one job)
    g5ht-analysis slurm kinematics --stage extract --worms worm001 worm003
    g5ht-analysis slurm kinematics --stage basis
    g5ht-analysis kinematics --stage status                      which worms are ready, and the fix for the rest

Stages
    extract   read <dataset>/nir/nir_rez.h5 + sync_results.h5 once -> cache/kinematics/<worm>.npz (minutes per worm:
              a cold Lustre read of per_frame/angles; Slurm only). Refuses format_version 1 files (velocity sign
              bug) unless --allow-v1.
    basis     pooled PCA of every cached worm's angles -> cache/kinematics/eigenworms.npz (seconds; reads the caches)
    status    table of what each worm has (worm cache, NIR format, kinematics cache, basis)
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'extract': dict(array=True, cpus=2, mem='8G', time='0:45:00', worms='all',
                    doc='nir_rez.h5 -> cache/kinematics/<worm>.npz (20 Hz angles, speed, curvature, clocks)'),
    'basis': dict(array=False, cpus=2, mem='8G', time='0:20:00', after=['extract'],
                  doc='pooled eigenworm PCA -> cache/kinematics/eigenworms.npz'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis kinematics', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('extract', 'basis', 'status'), default='status')
    ap.add_argument('--worm', nargs='+', help='worm name(s)')
    ap.add_argument('--all-worms', action='store_true')
    ap.add_argument('--allow-v1', action='store_true', help='extract format_version 1 NIR files too (bad velocity sign)')
    ap.add_argument('--n-per-worm', type=int, default=4000, help='basis: valid frames sampled per worm')
    ap.add_argument('--arc-um', type=float, help='basis: µm from the nose analysed (default config.KinCfg.arc_um)')
    ap.add_argument('--out', help='output directory (default cache/kinematics)')
    return ap


def main(argv=None) -> int:
    import os
    from ..common.registry import ALL
    from . import basis as B, data as KD
    args = build_parser().parse_args(argv)
    if args.stage == 'status':
        import pandas as pd
        with pd.option_context('display.width', 200, 'display.max_colwidth', 100, 'display.max_rows', 200):
            print(KD.status(args.worm))
        return 0
    if args.stage == 'extract':
        names = args.worm or list(ALL)
        bad = 0
        for n in names:
            try:
                KD.extract(n, args.out, allow_v1=args.allow_v1)
            except (FileNotFoundError, RuntimeError) as e:
                print(f'[kinematics] {n}: skipped ({e})')
                bad += 1
        return 0 if bad < len(names) else 1
    if args.stage == 'basis':
        names = args.worm or list(ALL)
        from .config import KinCfg
        kc = KinCfg() if args.arc_um is None else KinCfg(arc_um=args.arc_um)
        out = os.path.join(args.out, os.path.basename(B.path(kc.arc_um))) if args.out else None
        B.fit(names, kc, n_per_worm=args.n_per_worm, out=out, cache_dir_=args.out)
        return 0
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
