"""Driver of the flow-dynamics study (notebook 20): ``g5ht-analysis flowdyn --stage ...``.

    # run the estimator on one worm -> cache/flowdyn/<worm>_flow.npz   (~1.5 min, < 3 GB; fine on a login node)
    g5ht-analysis flowdyn --stage estimate --worm worm001
    # events, source / sink tables, per-position kinetics, no-transport models -> cache/flowdyn/<worm>_*.csv, _models.npz
    g5ht-analysis flowdyn --stage analyze --worm worm001
    # side-by-side movie of the whole recording + one clip per rise -> movies/flowdyn/
    g5ht-analysis flowdyn --stage movies --worm worm001 [--no-clips] [--t0 F --t1 F] [--centred]
    # signal | rate of change (decays outlined) | flow arrows, full movie + one clip per cycle -> movies/flowdyn/*_trio.mp4
    g5ht-analysis flowdyn --stage trio --worm worm001 [--past-only] [--rate frac] [--field rate] [--no-clips] [--t0 F --t1 F]
    # the same fit with a gain / loss term (notebook 21) -> cache/flowdyn/<worm>_source.npz, _source_models.npz
    g5ht-analysis flowdyn --stage source --worm worm001 [--models mult add]   # default: mult
    # any parameter of flowdyn.config: --set flow.sigma_w_t=8 --set release.step_um=25

Slurm:  g5ht-analysis slurm flowdyn --chain --worms worm001          (estimate -> analyze + movies)
        g5ht-analysis slurm flowdyn --stage estimate --worms worm001 worm002
"""
from __future__ import annotations

import argparse
import ast
import os
import time

import numpy as np
import pandas as pd

from ..common.paths import cache_dir, movie_dir
from ..common.registry import ALL
from . import data as DA
from . import kinetics as KI
from . import project as P
from . import release as RL
from .config import Config

SLURM_STAGES = {
    'estimate': dict(array=True, cpus=2, mem='12G', time='0:30:00', worms='flow',
                     doc='the estimator on one worm -> cache/flowdyn/<worm>_flow.npz'),
    'analyze':  dict(array=True, cpus=2, mem='12G', time='0:45:00', worms='flow', after=['estimate'],
                     doc='events, source / sink tables, kinetics, no-transport models per worm'),
    'source':   dict(array=True, cpus=2, mem='14G', time='0:45:00', worms='flow', after=['estimate'],
                     doc='the fits with a gain / loss term (notebook 21) -> cache/flowdyn/<worm>_source*.npz'),
    'movies':   dict(array=True, cpus=2, mem='10G', time='2:30:00', worms='flow', after=['estimate'],
                     doc='side-by-side movie + event clips per worm'),
    'trio':     dict(array=True, cpus=2, mem='14G', time='1:30:00', worms='flow', after=['estimate'],
                     doc='three-panel movie (signal | rate of change | flow) + event clips per worm'),
}


def slurm_commands(worm: str, stages=('estimate', 'analyze', 'movies')) -> list:
    """The commands that run ``stages`` for one worm on Slurm (printed by the notebook when RUN_FLOW = 'slurm')."""
    if tuple(stages) == ('estimate', 'analyze', 'movies'):
        return [f'g5ht-analysis slurm flowdyn --chain --worms {worm}',
                f'# or one stage at a time:',
                *[f'g5ht-analysis slurm flowdyn --stage {s} --worms {worm}' for s in stages],
                f'# without Slurm (login node, ~1.5 min):  g5ht-analysis flowdyn --stage estimate --worm {worm}']
    return [f'g5ht-analysis slurm flowdyn --stage {s} --worms {worm}' for s in stages]


# ----------------------------------------------------------------------------- stages as functions
def estimate(cfg: Config, save: bool = True, log=print) -> dict:
    """Load the recording, run the estimator, write the cache. Returns the bundle."""
    t0 = time.time()
    fields = DA.load_fields(cfg)
    log(f'[flowdyn] {cfg.load.worm}: frames {fields["S"].shape}, dt {fields["dt"]:.3f} s (loaded in {time.time() - t0:.0f} s)')
    B = DA.make_bundle(fields, cfg, log=log)
    if save:
        p = DA.save_flow(B)
        log(f'[flowdyn] -> {p} ({os.path.getsize(p) / 1e6:.0f} MB, {time.time() - t0:.0f} s)')
    return B


def _models_path(B: dict) -> str:
    return os.path.join(cache_dir(DA.STUDY), f"{B['name']}_models.npz")


def model_kymos(B: dict, EV: dict, cfg: Config, PR: dict | None = None, cache: bool = True, log=print) -> dict:
    """Apparent-flow kymographs of the no-transport models ({model: kymos}, '_windows'); cached on disk and reused
    while the events and parameters are unchanged."""
    from ..common.io import load_npz, save_npz
    key = dict(ids=','.join(EV['used']['id']), f0=EV['used']['f0'].to_numpy(int), params=repr(sorted(cfg.flow_params().items())),
               kin=repr(cfg.kin))
    p = _models_path(B)
    if cache and os.path.exists(p):
        z = load_npz(p)
        if z.get('ids') == key['ids'] and z.get('params') == key['params'] and z.get('kin') == key['kin'] \
                and np.array_equal(np.atleast_1d(z['f0']), key['f0']):
            return dict({k: z['km'][k] for k in z['km']}, _windows=z['windows'])
    t0 = time.time()
    M = KI.model_movies(B, EV, cfg.kin, PR=PR)
    win = M.pop('_windows')
    KM = KI.model_flows(B, M, cfg)
    del M
    keep = ('ux', 'uy', 'div', 'S', 'x', 't')
    KM = {k: {kk: v[kk] for kk in keep} for k, v in KM.items()}
    if log:
        log(f'[flowdyn] no-transport models through the estimator: {time.time() - t0:.0f} s')
    if cache and not B['name'].startswith('synthetic'):
        save_npz(dict(key, km=KM, windows=win), p)
    return dict(KM, _windows=win)


def analyze(B: dict, cfg: Config, EV: dict | None = None, models: bool = True, cache: bool = True, log=print) -> dict:
    """Everything the notebook plots, from a flow bundle. Returns dict with

    EV, cyc, frames      events (data.events), rise → fall cycles, trigger frames
    K, Kc, ser           kymographs of the centred / past-only field, per-frame series
    R, F, C, summary     source table (rises), sink table (falls), paired cycle table, summary
    tracks, latency      sign-flip track through each cycle, and its spreading → converging time relative to the peak
    FR, RR, FRc, het     per-position fall / rise rates, coarse rates (lam, x), heterogeneity test
    PR                   per-pixel rates
    KM, cmp, MS, net     model kymographs, R² table, model source / sink positions, net u_x   (if ``models``)
    SG, verdict          transport signatures per fall, the verdict table"""
    kc = cfg.kin
    if EV is None:
        EV = DA.events(B, cfg)
    cyc = DA.cycles(EV)
    K, Kc = P.kymos(B, cfg, 'u'), P.kymos(B, cfg, 'uc')
    A = dict(EV=EV, cyc=cyc, frames=DA.event_frames(B, EV), K=K, Kc=Kc, ser=P.series(B, K, active_speed=cfg.eta.active_speed))
    ev = EV['used']
    falls, rises = ev[ev.kind == 'fall'], ev[ev.kind == 'rise']
    A['R'], A['F'] = RL.rise_table(B, K, EV, cfg), RL.fall_table(B, K, EV, cfg)
    A['C'] = RL.cycle_table(A['R'], A['F'], cyc)
    A['summary'] = RL.summary(A['R'], A['F'], A['C'])
    xs_ev = pd.concat([A['R'].set_index('id')['x_flow'], A['F'].set_index('id')['x_flow']]) if len(A['R']) or len(A['F']) else pd.Series(dtype=float)
    A['x_ref'] = float(np.nanmedian(xs_ev)) if xs_ev.notna().any() else np.nan       # where the events sit along A-P

    def _ref(c):                                           # this cycle's source / sink, else the recording's typical one
        v = np.nanmean([xs_ev.get(c.rise, np.nan), xs_ev.get(c.fall, np.nan)]) if xs_ev.reindex([c.rise, c.fall]).notna().any() else np.nan
        return v if np.isfinite(v) else A['x_ref']
    A['tracks'] = {c.rise: RL.flip_track(K, c.f0, c.f1, B['dt'], cfg, x_ref=_ref(c)) for c in cyc.itertuples()}
    A['latency'] = pd.DataFrame([dict(rise=c.rise, fall=c.fall, latency_s=RL.flip_latency(A['tracks'][c.rise], B['t'][c.fp]))
                                 for c in cyc.itertuples()])
    A['FR'] = KI.fall_rates(K['S'], falls, B['dt'], kc, B['ok'], cfg.release.smooth_um)
    A['RR'] = KI.rise_rates(K['S'], rises, B['dt'], kc, cfg.release.smooth_um)
    lam_c, x_c = KI.coarsen(A['FR']['lam'], K['x'], kc.coarse)
    A['FRc'] = dict(lam=lam_c, x=x_c, t_half=KI.coarsen(A['FR']['t_half'], K['x'], kc.coarse)[0])
    A['het'] = KI.heterogeneity(lam_c, kc.n_perm)
    A['het']['r2_med'] = float(np.nanmedian(A['FR']['r2'])) if np.isfinite(A['FR']['r2']).any() else np.nan
    A['PR'] = KI.pixel_rates(B, falls, kc)
    A['SG'] = KI.signatures(B, K, A['F'], cfg) if len(A['F']) else pd.DataFrame()
    if models and len(ev):
        A['KM'] = model_kymos(B, EV, cfg, PR=A['PR'], cache=cache, log=log)
        win = A['KM'].pop('_windows')
        A['windows'] = win
        A['cmp'] = KI.compare(K, A['KM'], win)
        A['MS'] = KI.model_sinks(B, A['KM'], A['F'], A['R'], cfg)
        A['net'] = KI.net_flow(K, A['KM'], win)
    else:
        A['KM'], A['cmp'], A['MS'], A['windows'], A['net'] = {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    A['verdict'] = KI.verdict(A['cmp'], A['MS'], A['SG'], A['het'], A['C'], A['net'])
    return A


def export(B: dict, A: dict, out_dir: str | None = None) -> list:
    """Write the tables of an analysis as CSV: <worm>_{events,sources,sinks,cycles,summary,signatures,models,verdict}.csv."""
    out_dir = out_dir or cache_dir(DA.STUDY)
    tabs = dict(events=A['EV']['ev'], sources=A['R'], sinks=A['F'], cycles=A['C'], summary=A['summary'], signatures=A['SG'],
                models=A['cmp'], model_positions=A['MS'], verdict=A['verdict'], latency=A['latency'])
    paths = []
    for k, T in tabs.items():
        if T is not None and len(T):
            p = os.path.join(out_dir, f"{B['name']}_{k}.csv")
            T.to_csv(p, index=False)
            paths.append(p)
    x = A['FRc']['x']
    lam = pd.DataFrame(A['FRc']['lam'], index=A['FR']['ids'], columns=[f'{v:.1f}' for v in x])
    p = os.path.join(out_dir, f"{B['name']}_decay_rate_ap.csv")
    lam.to_csv(p)
    return paths + [p]


# ----------------------------------------------------------------------------- CLI
def _apply_sets(cfg: Config, sets) -> Config:
    for s in sets or []:
        key, val = s.split('=', 1)
        sec, name = key.split('.', 1)
        try:
            v = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            v = val
        cfg = cfg.with_(**{sec: {name: v}})
    return cfg


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='g5ht-analysis flowdyn', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=tuple(SLURM_STAGES), required=True)
    ap.add_argument('--worm', required=True, help='worm name (a key of worms.csv)')
    ap.add_argument('--signal', default='dRR0', choices=tuple(DA.SIGNAL_SPEC))
    ap.add_argument('--set', action='append', metavar='SECTION.NAME=VALUE', help='override a parameter of flowdyn.config')
    ap.add_argument('--no-models', action='store_true', help='analyze: skip the no-transport models')
    ap.add_argument('--models', nargs='+', default=['mult'], help='source: models fitted besides the plain one (mult add both)')
    ap.add_argument('--no-clips', action='store_true', help='movies: only the full movie')
    ap.add_argument('--no-full', action='store_true', help='movies: only the event clips')
    ap.add_argument('--centred', action='store_true', help='movies: the centred field instead of the past-only one')
    ap.add_argument('--t0', type=int, help='movies: first frame')
    ap.add_argument('--t1', type=int, help='movies: last frame')
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--past-only', action='store_true', help='trio: the past-only field (default: centred, same instant as ∂S/∂t)')
    ap.add_argument('--rate', default='abs', choices=('abs', 'frac'), help='trio: ∂S/∂t, or the fractional rate (∂S/∂t)/(S − floor)')
    ap.add_argument('--field', default='plain', choices=('plain', 'rate'),
                    help="trio: arrows of the plain estimator, or of the fit with a rate term (notebook 21, 'mult')")
    ap.add_argument('--jobs', type=int, default=1, help='(unused; accepted for the Slurm runner)')
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.worm not in ALL:
        ap.error(f'--worm must be one of {list(ALL)}')
    cfg = _apply_sets(Config().with_(load=dict(worm=args.worm, signal=args.signal)), args.set)
    t0 = time.time()
    if args.stage == 'estimate':
        estimate(cfg)
        return 0
    B = DA.load_flow(cfg)
    if args.stage == 'analyze':
        A = analyze(B, cfg, models=not args.no_models)
        with pd.option_context('display.width', 220, 'display.max_columns', 30, 'display.max_colwidth', 60):
            print(A['summary'].round(3).to_string(index=False))
            print(A['verdict'].to_string(index=False))
        for p in export(B, A):
            print(f'  {p}')
        print(f'done in {time.time() - t0:.0f} s')
        return 0
    if args.stage == 'source':
        from . import source as SO
        A = analyze(B, cfg)
        S = SO.analyze(B, A, cfg, SO.SourceCfg(models=tuple(args.models)))
        with pd.option_context('display.width', 220, 'display.max_columns', 30):
            for k in ('part', 'EF', 'netA'):
                if k in S:
                    print(S[k].round(3).to_string(index=False))
        for k, name in (('part', 'source_partition'), ('EF', 'source_event_flow')):
            p = os.path.join(cache_dir(DA.STUDY), f"{B['name']}_{name}.csv")
            S[k].to_csv(p, index=False)
            print(f'  {p}')
        print(f'done in {time.time() - t0:.0f} s')
        return 0
    if args.stage == 'trio':
        from . import movies as MV
        kw = dict(causal=args.past_only, rate=args.rate)
        suffix = ''
        if args.field == 'rate':
            from . import source as SO
            kw.update(field=SO.fit_cached(B, cfg, SO.SourceCfg(models=('mult',)))['mult'], causal=False,
                      flow_title='flow once a rate of change in place is allowed  ·  notebook 21 fit (same instant as above)')
            suffix = '_rate'
        paths = MV.render_trio(B, None, cfg, out_dir=movie_dir(DA.STUDY), full=not args.no_full, clips=not args.no_clips,
                               t0=args.t0, t1=args.t1, fps=args.fps, suffix=suffix, **kw)
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f} s')
        return 0
    if args.stage == 'movies':
        from . import movies as MV
        A = analyze(B, cfg, models=False)
        paths = MV.render_all(B, A, cfg, out_dir=movie_dir(DA.STUDY), full=not args.no_full, clips=not args.no_clips,
                              causal=not args.centred, t0=args.t0, t1=args.t1, fps=args.fps)
        for p in paths:
            print(f'  {p} ({os.path.getsize(p) / 1e6:.1f} MB)')
        print(f'done in {time.time() - t0:.0f} s')
        return 0
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
