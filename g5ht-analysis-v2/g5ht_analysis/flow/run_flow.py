"""Driver of the flow study (``g5ht-analysis flow --stage ...``; was run_flow.py + batch/launch_flow_slurm.py).

    # one worm, one signal: preprocessing, TV-L1 flow at every lag of W = k/2-frame integrated pairs (fwd + bwd), ILK
    # agreement, noise controls (band + sequence), window-mean / coherence summaries, front velocity
    # -> cache/flow/flow_<worm>_<signal>.npz
    g5ht-analysis flow --stage flow --worm worm001 --signal dRR0 --jobs 4
    # one worm (needs its flow caches): events, triggered fields with shift nulls, coherence with RFP, continuity
    # counterfactuals, tracers -> events_<worm>.npz
    g5ht-analysis flow --stage events --worm worm001
    # one worm: lag × frame-integration sweep (and σ_xy at the primary lag) -> sweep_<worm>.npz
    g5ht-analysis flow --stage sweep --worm worm001 --jobs 4
    # every cached worm: pooled tables and event statistics -> pooled.npz
    g5ht-analysis flow --stage pool
    # one worm: full movie and event clips -> movies/flow/
    g5ht-analysis flow --stage movie --worm worm001 [--k 8] [--no-clips] [--t0 .. --t1 ..] [--instant] [--panels S,R,ST,HSV,DIV,CURL]
    # flow-method bench (flow/methods.py; worm001 by default): one estimator per call on the raw z-max
    g5ht-analysis flow --stage bench --worm worm001 --bench-method stlk_bc --jobs 4
    g5ht-analysis flow --stage bench-pool --worm worm001        # scoreboard + agreement + montage moments -> bench_<worm>.npz
    g5ht-analysis flow --stage bench-movie --worm worm001       # side-by-side movie of every cached method
    # preprocessed data | data + one estimator's field (default stlk_bc, past-only); needs only bench_<worm>_<method>.npz
    g5ht-analysis flow --stage side-movie --worm worm001 [--bench-method stlk_bc] [--t0 .. --t1 ..] [--clips] [--speed-colors] [--centred]
    g5ht-analysis flow --stage bench-group [--worms worm001 worm002 worm004]   # flow/group.py -> bench_group_stlk_bc.npz

Slurm (``g5ht-analysis slurm flow --stage S`` or ``--chain``): see ``SLURM_STAGES`` / ``slurm_manifest`` below.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from ..common.registry import ALL, FLOW_WORMS
from . import flow as fl

# ----------------------------------------------------------------------------- Slurm stage table (launch_flow_slurm.py)
SLURM_STAGES = {
    'flow':        dict(array=True, cpus=4, mem='10G', time='2:30:00', worms='flow',
                        doc='worm × signal: flow at every lag -> flow_<worm>_<signal>.npz'),
    'sweep':       dict(array=True, cpus=4, mem='10G', time='2:30:00', worms='flow', doc='lag × integration sweep per worm'),
    'events':      dict(array=True, cpus=2, mem='16G', time='2:00:00', worms='flow', after=['flow'],
                        doc='events + triggered fields with shift nulls per worm'),
    'pool':        dict(array=False, cpus=4, mem='16G', time='1:00:00', after=['events'], doc='pooled tables over the cached worms'),
    'movie':       dict(array=True, cpus=2, mem='10G', time='2:30:00', worms='flow', after=['events'], doc='full movie + clips per worm'),
    'bench':       dict(array=True, cpus=4, mem='24G', time='2:30:00', worms='flow', blas_threads='all',
                        doc='worm × method: the flow-method bench (BLAS uses every CPU)'),
    'bench-pool':  dict(array=True, cpus=4, mem='16G', time='1:00:00', worms='flow', after=['bench'], doc='scoreboard per worm'),
    'bench-movie': dict(array=True, cpus=2, mem='10G', time='2:30:00', worms='flow', after=['bench-pool'], doc='bench movie per worm'),
    'side-movie':  dict(array=True, cpus=2, mem='10G', time='2:30:00', worms='flow', after=['bench'],
                        doc='preprocessed data | data + one method\'s field (default stlk_bc) per worm'),
    'bench-group': dict(array=False, cpus=4, mem='16G', time='1:00:00', after=['bench-pool'],
                        doc='1-D projections / ETAs / spread of stlk_bc pooled over worms'),
}


def slurm_manifest(stage: str, args) -> list:
    """Manifest lines for the array stages: ``<worm> --signal <s>`` (flow), ``<worm> --bench-method <m>`` (bench),
    ``<worm>`` otherwise. ``--worms`` overrides the default flow worms; ``--signal`` / ``--bench-method`` in the
    forwarded args (after ``--``) restrict the signals / methods (default: every signal, every bench method)."""
    from . import methods as fm

    worms = list(args.worms) if getattr(args, 'worms', None) else list(FLOW_WORMS)
    extra = list(getattr(args, 'extra', []) or [])

    def picks(flag, default):
        vals = [extra[i + 1] for i, a in enumerate(extra[:-1]) if a == flag]
        return vals or list(default)

    if stage == 'flow':
        return [f'{w} --signal {s}' for w in worms for s in picks('--signal', fl.SIGNALS)]
    if stage == 'bench':
        bworms = list(args.worms) if getattr(args, 'worms', None) else [fm.BENCH_WORM]
        return [f'{w} --bench-method {m}' for w in bworms for m in picks('--bench-method', fm.METHODS)]
    if stage == 'side-movie':
        sworms = list(args.worms) if getattr(args, 'worms', None) else [w for w in FLOW_WORMS
                                                                      if os.path.exists(fm.bench_path(w, 'stlk_bc'))] or [fm.BENCH_WORM]
        meths = picks('--bench-method', ['stlk_bc'])
        return [f'{w} --bench-method {m}' for w in sworms for m in meths]
    if stage in ('bench-pool', 'bench-movie'):
        return list(args.worms) if getattr(args, 'worms', None) else [fm.BENCH_WORM]
    return worms


# ----------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='g5ht-analysis flow', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=tuple(SLURM_STAGES), required=True)
    ap.add_argument('--worm', help='worm name (a key of worms.csv)')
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
    ap.add_argument('--clips', action='store_true', help='side-movie: also render clips around the first rises')
    ap.add_argument('--speed-colors', action='store_true', help='side-movie: colour arrows by speed')
    ap.add_argument('--centred', action='store_true', help='side-movie: centred field instead of the past-only one')
    ap.add_argument('--instant', action='store_true', help='movie: per-pair arrows instead of the window-mean field')
    ap.add_argument('--panels', default=','.join(('S', 'R', 'ST', 'HSV', 'DIV', 'FRONT')), help='movie panels (FRONT or CURL in the last slot)')
    ap.add_argument('--worms', nargs='*', help='pool / bench-group: worms to include (default: every cached worm)')
    ap.add_argument('--bench-method', help='bench: estimator key (flow.methods.METHODS); side-movie: default stlk_bc')
    ap.add_argument('--no-rfp', action='store_true', help='bench: skip the RFP-channel run')
    ap.add_argument('--no-null', action='store_true', help='bench: skip the noise-sequence null')
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    if args.stage in ('flow', 'events', 'sweep', 'movie', 'bench', 'bench-pool', 'bench-movie', 'side-movie') and args.worm not in ALL:
        ap.error(f'--worm must be one of {list(ALL)}')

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
        from . import movies as fmv
        paths = fmv.render_worm(args.worm, cache_dir=args.cache_dir, out_dir=args.movie_dir, k=args.k, fps=args.fps,
                                t0=args.t0, t1=args.t1, clips=not args.no_clips, instant=args.instant,
                                panels=tuple(p.strip() for p in args.panels.split(',') if p.strip()))
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f}s')
        return 0

    if args.stage == 'bench':
        from . import methods as fm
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
        from . import methods as fm
        out = fm.run_bench_pool(args.worm, args.cache_dir)
        p = fm.bench_path(args.worm, None, args.cache_dir)
        fl.save_npz(out, p)
        print(f'done in {time.time() - t0:.0f}s -> {p}')
        return 0

    if args.stage == 'bench-group':
        from . import group as fg
        names = args.worms or [n for n in fl.DEFAULT_WORMS if os.path.exists(fg.fm.bench_path(n, fg.METHOD, args.cache_dir))]
        out = fg.run_bench_group(names, args.cache_dir)
        p = fg.group_path(args.cache_dir)
        fl.save_npz(out, p)
        print(f'done in {time.time() - t0:.0f}s -> {p} ({os.path.getsize(p) / 1e6:.0f} MB)')
        return 0

    if args.stage == 'bench-movie':
        from . import movies as fmv
        paths = fmv.render_bench(args.worm, cache_dir=args.cache_dir, out_dir=args.movie_dir, fps=args.fps, t0=args.t0, t1=args.t1,
                                 clips=not args.no_clips)
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f}s')
        return 0

    if args.stage == 'side-movie':
        from . import movies as fmv
        paths = fmv.render_side_by_side(args.worm, method=args.bench_method or 'stlk_bc', cache_dir=args.cache_dir, out_dir=args.movie_dir,
                                        fps=args.fps, t0=args.t0, t1=args.t1, clips=args.clips, causal=not args.centred,
                                        speed_colors=args.speed_colors)
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f}s')
        return 0
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
