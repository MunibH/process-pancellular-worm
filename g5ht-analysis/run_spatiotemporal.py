#!/usr/bin/env python
"""2-D (time × A-P) coupling of the g5HT kymograph to locomotion (helpers in notebooks/spatiotemporal.py; results
are read by spatiotemporal_coupling_20261024.ipynb). Run under Slurm via batch/launch_spatiotemporal_slurm.py.
Needs the per-worm caches of run_norm_decode.py --stage cache.

    # one worm: spatial features, separability, time scales, gain maps, triggered kymographs, onset deltas,
    # posture artifact, location gating, crossing ETAs -> notebooks/spatiotemporal_cache/features_<name>.npz
    python run_spatiotemporal.py --stage features --worm worm001

    # one worm: per-bin encoding (M1 leaky integrator on velocity and speed, direction split) -> encode_<name>.csv/npz
    python run_spatiotemporal.py --stage encode --worm worm001 --jobs 4

    # all worms: nested decoding over feature sets, hazard model, 2-D tuning -> decode.csv, decode_preds.npz, pooled.npz
    python run_spatiotemporal.py --stage decode --jobs 8

    # K_fluc vs its level-only part β(x)·m0(t): per-bin encoders of the level kymograph -> encode_level_<name>.csv/npz,
    # and decoders from every bin × lag of K_fluc vs of the level -> decode_level.csv
    python run_spatiotemporal.py --stage encode_level --worm worm001 --jobs 4
    python run_spatiotemporal.py --stage decode_level --jobs 8
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'notebooks'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import norm_decode as nd  # noqa: E402
import spatiotemporal as st  # noqa: E402


def features(P: dict, n_shift: int, n_perm: int, log=print) -> dict:
    """Everything cheap for one worm (seconds to a few minutes; the gating permutations dominate)."""
    t0 = time.time()
    F = st.spatial_features(P)
    sep = st.separability(P['K_fluc'])
    ts = st.timescales(P['K_fluc'], P['dt'], sep)
    ts['propagation'] = st.propagation(ts['lag'], P['x'])
    gains = {v: st.gain_map(P, v, n_shift=n_shift) for v in st.BEH_VARS}
    gains['vel_lp_deriv'] = st.gain_map(P, 'vel_lp', n_shift=n_shift, deriv=True)
    gains['speed_lp_deriv'] = st.gain_map(P, 'speed_lp', n_shift=n_shift, deriv=True)
    etas = {ev: st.eta_kymo(P, ev, n_shift=n_shift) for ev in st.EVENTS}
    deltas = st.onset_deltas(F, P['T'], n_shift=max(n_shift, 200))
    art = st.artifact_kymo(P)
    log(f"  [{P['name']}] features/maps {time.time() - t0:.0f}s; share1 {sep['share1']:.2f}; "
        f"peak gain(vel) {gains['vel_lp']['peak_G']:.2f} at {gains['vel_lp']['peak_x']:.0f} µm; "
        f"reversal A peak {etas['reverse']['peak_A']:.2f} (n={etas['reverse']['n_events']})")
    t0 = time.time()
    gate = st.gating_map(P, F, n_perm=n_perm)
    cross = pd.concat([st.crossing_eta(P, th, n_shift=max(n_shift, 200)) for th in (1.0, 2.0, 4.0)], ignore_index=True)
    log(f"  [{P['name']}] gating {time.time() - t0:.0f}s")
    sep_small = {k: v for k, v in sep.items() if k != 'R'}
    return dict(name=P['name'], group=P['group'], dt=P['dt'], x=P['x'], F=F, sep=sep_small, ts=ts, gain=gains, eta=etas,
                deltas=deltas, artifact=art, gate=gate, cross=cross)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('features', 'encode', 'decode', 'encode_level', 'decode_level'), required=True)
    ap.add_argument('--worm', help='worm name (a key of norm_decode.ALL) for --stage features / encode')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=200)
    ap.add_argument('--n-perm', type=int, default=500)
    ap.add_argument('--cache-dir', default=st.CACHE_DIR)
    ap.add_argument('--source-cache', default=nd.CACHE_DIR, help='norm_decode per-worm caches')
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    worms = nd.load_all(cache_dir=args.source_cache)
    preps = st.prepare(worms)
    print(f'[prepare] {len(preps)} worms, scale {next(iter(preps.values()))["scale"]:.4f}, '
          f'B={len(next(iter(preps.values()))["x"])} bins, {time.time() - t0:.0f}s')

    if args.stage in ('features', 'encode', 'encode_level'):
        if args.worm not in preps:
            ap.error(f'--worm must be one of {list(preps)}')
        P = preps[args.worm]
        if args.stage == 'features':
            out = features(P, args.n_shift, args.n_perm)
            st.save_npz(out, st.features_path(args.worm, args.cache_dir))
        else:
            if args.worm in st.EXCLUDE_FIT:
                print(f'[{args.stage}] {args.worm} excluded (too short)')
                return 0
            if args.stage == 'encode':
                tab, kern = st.encode_bins(P, n_shift=args.n_shift, jobs=args.jobs)
            else:
                tab, kern = st.encode_bins(P, models=('leaky',), n_shift=args.n_shift, jobs=args.jobs, signal='level')
            tab.to_csv(st._p(args.worm, args.stage, args.cache_dir, 'csv'), index=False)
            np.savez_compressed(st._p(args.worm, f'{args.stage}_kernels', args.cache_dir), **kern)
            with pd.option_context('display.width', 200):
                print(tab.groupby(['model', 'var'])[['gain', 'tau', 'sd_beh', 'sd_beh_null95', 'frac_beh']].mean().round(3).to_string())
        print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
        return 0

    # decode: needs every worm's features (F) for the designs
    from joblib import Parallel, delayed
    cached = st.load_features(list(preps), args.cache_dir)
    missing = [n for n in st.fit_names(preps) if n not in cached]
    if missing:
        print(f'[decode] computing features live for {missing}')
        for n in missing:
            cached[n] = dict(F=st.spatial_features(preps[n]))
    feats = {n: cached[n]['F'] for n in cached}
    seps = {n: st.separability(preps[n]['K_fluc']) for n in cached}
    if args.stage == 'decode_level':
        XY = st.decode_inputs(preps, feats, seps, sets=st.LEVEL_SETS, builder=st.feature_sets_level)
        print('[decode_level] rows per worm:', {n: int(d['rows_ok'].sum()) for n, d in XY.items()},
              'columns per set:', {k: XY[next(iter(XY))][k].shape[1] for k in st.LEVEL_SETS})
        jobs = [(s, t) for s in st.LEVEL_SETS for t in st.DEC_TARGETS]
        out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(st.decode_set)(XY, s, t, args.n_shift, seed=i) for i, (s, t) in enumerate(jobs))
        res = pd.DataFrame([r for rows, _ in out for r in rows])
        res.to_csv(os.path.join(args.cache_dir, 'decode_level.csv'), index=False)
        with pd.option_context('display.width', 250, 'display.max_columns', 30):
            print(st.decode_summary(res, base='level').round(3).to_string())
        print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
        return 0
    XY = st.decode_inputs(preps, feats, seps)
    jobs = [(s, t) for s in st.FEATURE_SETS for t in st.DEC_TARGETS]
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(st.decode_set)(XY, s, t, args.n_shift, seed=i) for i, (s, t) in enumerate(jobs))
    rows, preds = [], {}
    for r, p in out:
        rows += r
        preds.update(p)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.cache_dir, 'decode.csv'), index=False)
    np.savez_compressed(os.path.join(args.cache_dir, 'decode_preds.npz'), **preds)
    th = st.choose_front_theta(feats, preps)
    print(f'[decode] front threshold for the hazard / tuning analyses: θ = {th:g} pooled SD')
    hz = st.hazard_by_front(preps, feats, theta=th)
    tun = {v: st.tuning_2d(preps, feats, v, theta=th) for v in ('is_reverse', 'vel_lp', 'speed_lp')}
    st.save_npz(dict(front_theta=th, hazard={k: v for k, v in hz.items() if k not in ('auc', 'auc_m0')},
                     hazard_auc=pd.DataFrame({'auc': hz.get('auc', {}), 'auc_m0': hz.get('auc_m0', {})}), tuning=tun),
                os.path.join(args.cache_dir, 'pooled.npz'))
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(st.decode_summary(res).round(3).to_string())
        if 'coef' in hz:
            print('hazard coef (front per 10 µm, m0):', np.round(hz['coef'], 3), 'CI', np.round(hz['coef_lo'], 3), np.round(hz['coef_hi'], 3))
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
