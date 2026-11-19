"""Behaviour states (notebook 17): features, HMM fits, decoding, per-worm summaries.

    g5ht-analysis slurm states --chain                    basis -> features -> fit (array) -> decode -> summary
    g5ht-analysis slurm states --stage fit -- --model loco --k 5     one extra fit
    g5ht-analysis states --stage status

Stages
    basis      pooled eigenworms of the feat.arc_um stretch -> cache/kinematics/eigenworms_arc<µm>.npz
    features   every worm's 20 Hz features + bending -> cache/states/features.npz
    fit        one task per (model, K): leave-worms-out likelihood + full fit + GMM -> cache/states/fits/
    decode     choose K, order / name the states -> model_<model>.npz; classify every worm -> <worm>.npz
    summary    per-worm tables relating states / bending to the signal -> cache/states/summary/<worm>.csv
    status     what exists

Options forwarded to every stage (after ``--`` with slurm): --arc-um, --signed, --k-loco / --k-head / --k-nose / --k-joint.
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'basis': dict(array=False, cpus=2, mem='8G', time='0:20:00', doc='pooled eigenworms of the 650 µm stretch'),
    'features': dict(array=False, cpus=2, mem='12G', time='0:40:00', after=['basis'], doc='20 Hz features + bending, all worms'),
    'fit': dict(array=True, cpus=4, mem='12G', time='2:00:00', after=['features'], blas_threads=4,
                doc='HMM per (model, K): held-out likelihood, full fit, GMM baseline'),
    'decode': dict(array=False, cpus=2, mem='12G', time='0:40:00', after=['fit'], doc='choose K, name states, classify every worm'),
    'summary': dict(array=False, cpus=2, mem='12G', time='1:00:00', after=['decode'], doc='states / bending vs signal, per worm'),
}


def slurm_manifest(stage: str, args) -> list:
    from .config import Config
    extra = list(getattr(args, 'extra', []) or [])
    pick = lambda flag: [extra[i + 1] for i, a in enumerate(extra[:-1]) if a == flag]      # noqa: E731
    mc = Config().model
    models = pick('--model') or list(mc.models)
    ks = [int(k) for k in pick('--k')] or list(mc.k_range)
    return [f'- --model {m} --k {k}' for m in models for k in ks]


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis states', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('basis', 'features', 'fit', 'decode', 'summary', 'status'), default='status')
    ap.add_argument('--worm', nargs='+')
    ap.add_argument('--model', action='append', choices=('loco', 'head', 'nose', 'joint'))
    ap.add_argument('--k', action='append', type=int)
    ap.add_argument('--arc-um', type=float)
    ap.add_argument('--signed', action='store_true', help='also use the signed eigenworm / curvature features')
    for m in ('loco', 'head', 'nose', 'joint'):
        ap.add_argument(f'--k-{m}', type=int, help=f'fix the number of {m} states (decode)')
    return ap


def config(args):
    from .config import Config
    cfg = Config()
    if args.arc_um:
        cfg = cfg.with_(feat=dict(arc_um=args.arc_um))
    if args.signed:
        cfg = cfg.with_(feat=dict(signed=True))
    ks = {f'k_{m}': getattr(args, f'k_{m}') for m in ('loco', 'head', 'nose', 'joint') if getattr(args, f'k_{m}') is not None}
    return cfg.with_(model=ks) if ks else cfg


def status():
    import os
    import pandas as pd
    from ..common.registry import ALL
    from ..kinematics import basis as B
    from ..kinematics.data import kin_path
    from . import features as FT, model as MD
    cfg = config(build_parser().parse_args([]))
    print(f'basis ({cfg.feat.arc_um:g} µm): {os.path.exists(B.path(cfg.feat.arc_um))}   features: '
          f'{os.path.exists(FT.path())}')
    for m in MD.MODELS:
        c = MD.k_curve(m)
        ok = os.path.exists(MD.model_path(m))
        print(f'{m}: fits K = {list(c.k) if len(c) else []}; chosen: {MD.Model(m).k if ok else None}')
    rows = [dict(worm=n, kin_cache=os.path.exists(kin_path(n)), states=os.path.exists(MD.worm_path(n)),
                 summary=os.path.exists(os.path.join(MD.cdir('summary'), f'{n}.csv'))) for n in ALL]
    print(pd.DataFrame(rows).set_index('worm'))


def main(argv=None) -> int:
    from ..common.registry import ALL
    args = build_parser().parse_args(argv)
    if args.stage == 'status':
        status()
        return 0
    cfg = config(args)
    names = args.worm or list(ALL)
    if args.stage == 'basis':
        from ..kinematics import basis as B
        B.fit(names, cfg.feat_cfg().kin)
        return 0
    from . import features as FT, model as MD
    if args.stage == 'features':
        FT.build(names, cfg)
        return 0
    if args.stage == 'fit':
        F = FT.Features()
        for m in (args.model or cfg.model.models):
            for k in (args.k or cfg.model.k_range):
                MD.fit_k(m, k, cfg, F)
        return 0
    if args.stage == 'decode':
        F = FT.Features()
        MD.select(cfg, args.model)
        for n in (args.worm or F.worms):
            MD.decode(n, cfg, F, args.model)
        return 0
    if args.stage == 'summary':
        from . import evoke as EV
        bad = 0
        for n in names:
            try:
                EV.save_summary(n, cfg)
            except Exception as e:                                   # noqa: BLE001
                print(f'[states] {n}: skipped ({type(e).__name__}: {e})')
                bad += 1
        return 0 if bad < len(names) else 1
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
