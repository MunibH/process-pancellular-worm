#!/usr/bin/env python
"""2-D optical flow of the z-projected g5HT pattern (helpers in notebooks/flow.py; figures in notebooks/flow_figures.py;
movies in notebooks/flow_movies.py; results read by flow_fields_20261026.ipynb). Run under Slurm via
batch/launch_flow_slurm.py.

    # one worm, one signal: preprocessing, TV-L1 flow at every lag of W = k/2-frame integrated pairs (fwd + bwd), ILK
    # agreement, noise controls (band + sequence), window-mean / coherence summaries, front velocity
    # -> notebooks/flow_cache/flow_<worm>_<signal>.npz
    python run_flow.py --stage flow --worm worm001 --signal dRR0 --jobs 4

    # one worm (needs its flow caches): events, triggered fields with shift nulls, coherence with RFP, continuity
    # counterfactuals, tracers -> events_<worm>.npz
    python run_flow.py --stage events --worm worm001

    # one worm: lag × frame-integration sweep (and σ_xy at the primary lag) -> sweep_<worm>.npz
    python run_flow.py --stage sweep --worm worm001 --jobs 4

    # every cached worm: pooled tables and event statistics -> pooled.npz
    python run_flow.py --stage pool

    # one worm: full movie and event clips (window-mean field, coherence-masked arrows, front-velocity panel) -> movies/flow/
    python run_flow.py --stage movie --worm worm001 [--k 8] [--no-clips] [--t0 .. --t1 ..] [--instant] [--panels S,R,ST,HSV,DIV,CURL]

    # flow-method bench (notebooks/flow_methods.py; worm001 by default): one estimator per call on the raw z-max, scored
    # (held-out warp R², noise-sequence null, RFP specificity, stability) -> bench_<worm>_<method>.npz
    python run_flow.py --stage bench --worm worm001 --bench-method stlk_exp --jobs 4
    # scoreboard + agreement + montage moments from the per-method caches -> bench_<worm>.npz
    python run_flow.py --stage bench-pool --worm worm001
    # side-by-side movie of every cached method (full + rise clips) -> movies/flow/bench_<worm>.mp4
    python run_flow.py --stage bench-movie --worm worm001
    # group stage (notebooks/flow_group.py): per-worm 1-D projections, event-triggered 1-D velocity with shift nulls,
    # release spread / speed, pooled across the cached worms -> bench_group_stlk_bc.npz
    python run_flow.py --stage bench-group [--worms worm001 worm002 worm004]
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

import flow as fl  # noqa: E402
import norm_decode as nd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('flow', 'events', 'sweep', 'pool', 'movie', 'bench', 'bench-pool', 'bench-movie', 'bench-group'), required=True)
    ap.add_argument('--worm', help='worm name (a key of norm_decode.ALL)')
    ap.add_argument('--signal', default='dRR0', choices=fl.SIGNALS)
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=fl.N_SHIFT)
    ap.add_argument('--method', default='tvl1', choices=('tvl1', 'ilk', 'farneback'))
    ap.add_argument('--cache-dir', default=fl.CACHE_DIR)
    ap.add_argument('--movie-dir', default=fl.MOVIE_DIR)
    ap.add_argument('--k', type=int, default=fl.LAG_PRIMARY)
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--t0', type=int)
    ap.add_argument('--t1', type=int)
    ap.add_argument('--no-clips', action='store_true')
    ap.add_argument('--instant', action='store_true', help='movie: per-pair arrows instead of the window-mean field')
    ap.add_argument('--panels', default=','.join(('S', 'R', 'ST', 'HSV', 'DIV', 'FRONT')), help='movie panels (FRONT or CURL in the last slot)')
    ap.add_argument('--worms', nargs='*', help='pool: worms to include (default: every cached worm)')
    ap.add_argument('--bench-method', help='bench: estimator key (notebooks/flow_methods.METHODS)')
    ap.add_argument('--no-rfp', action='store_true', help='bench: skip the RFP-channel run')
    ap.add_argument('--no-null', action='store_true', help='bench: skip the noise-sequence null')
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    if args.stage in ('flow', 'events', 'sweep', 'movie', 'bench', 'bench-pool', 'bench-movie') and args.worm not in nd.ALL:
        ap.error(f'--worm must be one of {list(nd.ALL)}')

    if args.stage == 'flow':
        fields = fl.load_fields(args.worm, signals=(args.signal,))
        params = dict(fl.PARAMS, method=args.method)
        out = fl.run_flow_stage(fields, args.signal, args.method, jobs=args.jobs, params=params)
        p = fl.flow_path(args.worm, args.signal, args.cache_dir)
        fl.save_npz(out, p)
        rows = [dict(k=int(k[1:]), w=L.get('w', 1), q50=L['speed']['q50'], q90=L['speed']['q90'], noise_lo=out['noise'][k]['q50_lo'],
                     noise_hi=out['noise'][k]['q50'], seq=out['noise'][k]['seq']['q50'], wm_q50=L['wm']['speed']['q50'],
                     seq_wm=out['noise'][k]['seq']['wm_q50'], coh_frac=L['wm']['coh_frac'], seq_coh=out['noise'][k]['seq']['coh_frac'],
                     rel=L['rel_frac'], r2_adv=L.get('r2_adv', np.nan))
                for k, L in out['lags'].items()]
        with pd.option_context('display.width', 200):
            print(pd.DataFrame(rows).round(3).to_string(index=False))
        print(f"front velocity |v_n| q50 {out['front']['abs_speed']['q50']:.3f} µm/s, defined on {out['front']['defined_frac']:.2f}")
        print(f'done in {time.time() - t0:.0f}s -> {p} ({os.path.getsize(p) / 1e6:.0f} MB)')
        return 0

    if args.stage == 'events':
        out = fl.run_events_stage(args.worm, args.cache_dir, n_shift=args.n_shift)
        p = fl.events_path(args.worm, args.cache_dir)
        fl.save_npz(out, p)
        print(out['event_table'].to_string(index=False))
        for k, rows in out['continuity'].items():
            print(f'continuity {k}: ' + ', '.join(f"{cn} R²_adv={v['r2_adv']:.3f}" for cn, v in rows.items()))
        print(f'done in {time.time() - t0:.0f}s -> {p} ({os.path.getsize(p) / 1e6:.0f} MB)')
        return 0

    if args.stage == 'sweep':
        fields = fl.load_fields(args.worm, signals=(args.signal,))
        out = fl.run_sweep_stage(fields, args.signal, jobs=args.jobs)
        p = fl.sweep_path(args.worm, args.cache_dir)
        fl.save_npz(out, p)
        with pd.option_context('display.width', 250, 'display.max_columns', 30):
            print(out['table'].round(3).to_string(index=False))
        print(f'done in {time.time() - t0:.0f}s -> {p}')
        return 0

    if args.stage == 'pool':
        names = args.worms or fl.cached_worms(args.cache_dir)
        out = fl.pool(names, args.cache_dir)
        p = fl.pooled_path(args.cache_dir)
        fl.save_npz(out, p)
        with pd.option_context('display.width', 250, 'display.max_columns', 40):
            cols = ['worm', 'group', 'signal', 'k', 'w', 'q50', 'noise_q50_lo', 'noise_q50', 'seq_q50', 'wm_q50', 'seq_wm_q50', 'coh_frac', 'seq_coh_frac', 'rel_frac', 'r2_adv']
            print(out['speed'][[c for c in cols if c in out['speed']]].round(3).to_string(index=False))
            if len(out.get('front', [])):
                print(out['front'].round(3).to_string(index=False))
            if len(out['continuity']):
                print(out['continuity'].groupby(['group', 'k', 'field'])['r2_adv'].mean().round(3).to_string())
        print(f'done in {time.time() - t0:.0f}s -> {p}')
        return 0

    if args.stage == 'movie':
        import flow_movies as fm
        paths = fm.render_worm(args.worm, cache_dir=args.cache_dir, out_dir=args.movie_dir, k=args.k, fps=args.fps,
                               t0=args.t0, t1=args.t1, clips=not args.no_clips, instant=args.instant,
                               panels=tuple(p.strip() for p in args.panels.split(',') if p.strip()))
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f}s')
        return 0

    if args.stage == 'bench':
        import flow_methods as fm
        if args.bench_method not in fm.METHODS:
            ap.error(f'--bench-method must be one of {list(fm.METHODS)}')
        fields = fl.load_fields(args.worm, signals=('dRR0', 'rfp'))
        out = fm.run_bench_method(fields, args.bench_method, jobs=args.jobs, cache_dir=args.cache_dir,
                                  with_rfp=not args.no_rfp, with_null=not args.no_null)
        p = fm.bench_path(args.worm, args.bench_method, args.cache_dir)
        fl.save_npz(out, p)
        print(f'done in {time.time() - t0:.0f}s -> {p} ({os.path.getsize(p) / 1e6:.0f} MB)')
        return 0

    if args.stage == 'bench-pool':
        import flow_methods as fm
        out = fm.run_bench_pool(args.worm, args.cache_dir)
        p = fm.bench_path(args.worm, None, args.cache_dir)
        fl.save_npz(out, p)
        print(f'done in {time.time() - t0:.0f}s -> {p}')
        return 0

    if args.stage == 'bench-group':
        import flow_group as fg
        names = args.worms or [n for n in fl.DEFAULT_WORMS if os.path.exists(fg.fm.bench_path(n, fg.METHOD, args.cache_dir))]
        out = fg.run_bench_group(names, args.cache_dir)
        p = fg.group_path(args.cache_dir)
        fl.save_npz(out, p)
        print(f'done in {time.time() - t0:.0f}s -> {p} ({os.path.getsize(p) / 1e6:.0f} MB)')
        return 0

    if args.stage == 'bench-movie':
        import flow_movies as fmv
        paths = fmv.render_bench(args.worm, cache_dir=args.cache_dir, out_dir=args.movie_dir, fps=args.fps, t0=args.t0, t1=args.t1,
                                 clips=not args.no_clips)
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f}s')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
