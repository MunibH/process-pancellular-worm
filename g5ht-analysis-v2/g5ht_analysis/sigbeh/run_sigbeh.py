"""Signal <-> behaviour (notebook 19): per-worm summary tables for the across-worm section.

    g5ht-analysis slurm sigbeh --stage summary --all-worms      one worm per task
    g5ht-analysis sigbeh --stage summary --worm worm001
    g5ht-analysis sigbeh --stage status

summary   cache/sigbeh/summary/<worm>_behaviours.csv   one row per behaviour column (analyses.summary)
          cache/sigbeh/summary/<worm>_events.csv       one row per bout kind (analyses.event_summary)
          cache/sigbeh/summary/<worm>_signal.csv       the zigzag rises / falls with their metrics
          ..._falls.csv, _fallrev.csv, _revloc.csv     falls / rises against reversals (revfall)
          ..._hazard.npz                               hazard maps of reversal onsets and movement starts / stops
                                                       (horizons, intervals, lags, S x dS/dt, phase, along the head)
          ..._fallstack.npz                            the A-P signal around every fall, with / without a reversal
          ..._frames.csv                               per-volume table for the pooled onset model
          ..._coherence.csv                            coherence of S with each behaviour at the slow cycle
          ..._motion.csv                               motion energy: scores of every candidate formulation, scales
          (read by sigbeh.pooled for notebook 19 §13)
Needs the worm cache and cache/kinematics/<worm>.npz (g5ht-analysis slurm kinematics --chain).
"""
from __future__ import annotations

import argparse
import os

SLURM_STAGES = {
    'summary': dict(array=True, cpus=2, mem='12G', time='0:40:00', worms='all',
                    doc='signal vs behaviour summary tables of one worm (notebook 19 §13)'),
}


def out_dir() -> str:
    from ..common.paths import cache_dir
    p = os.path.join(cache_dir('sigbeh'), 'summary')
    os.makedirs(p, exist_ok=True)
    return p


def run_one(name: str, cfg=None) -> dict:
    from . import analyses as AN, data as SD, events as EV
    from .config import Config
    cfg = (cfg or Config()).with_(load=dict(worm=name))
    d = SD.load(cfg)
    det, ev, kept = SD.signal_events(d)
    B = EV.table(d)
    out = {}
    for tag, T in (('behaviours', AN.summary(d, B, kept)), ('events', AN.event_summary(d, B)),
                   ('signal', ev.assign(worm=name))):
        out[tag] = os.path.join(out_dir(), f'{name}_{tag}.csv')
        T.to_csv(out[tag], index=False)
    print(f'[sigbeh] {name}: {len(kept)} kept rises / falls, {len(B)} bouts -> {out_dir()}')
    try:
        out.update(run_extra(d, kept, B))
    except Exception as e:                                           # noqa: BLE001  the tables above stay valid
        print(f'[sigbeh] {name}: pooled-analysis files skipped ({type(e).__name__}: {e})')
    return out


def event_sets(d, B, M) -> dict:
    """{name: (onset rows, at-risk mask)} for the hazard analyses: reversal onsets (at risk = not reversing),
    movement starts (at risk = still) and movement stops (at risk = moving)."""
    from . import events as EV
    on, off = EV.all_onsets(d, B), EV.all_offsets(d, B)
    out = {}
    if 'reversal' in M:
        out['reversal'] = (on.get('reversal', []), ~M['reversal'])
    if 'moving' in M:
        out['move_start'] = (on.get('moving', []), ~M['moving'])
        out['move_stop'] = (off.get('moving', []), M['moving'])
    return out


def run_extra(d, kept, B, group: str | None = None) -> dict:
    import numpy as np
    import pandas as pd
    from ..common.registry import ALL
    from . import analyses as AN, ap as AP, data as SD, events as EV, revfall as RF
    name, cfg = d.name, d.cfg
    grp = group or ALL[name].group
    path = lambda tag, ext='csv': os.path.join(out_dir(), f'{name}_{tag}.{ext}')            # noqa: E731
    out = {}
    M, _ = EV.masks(d)
    tab = RF.fall_table(d, kept)
    for tag, T in (('falls', tab), ('fallrev', RF.fall_summary(d, tab)), ('revloc', RF.reversal_location(d, kept).reset_index())):
        out[tag] = path(tag)
        T.assign(worm=name, group=grp).to_csv(out[tag], index=False)
    # hazard maps
    Z = dict(group=np.array(grp))
    has_kymo = d.extra.get('kymo') is not None or 'sigbeh_kymo' in d.extra
    for ev, (ix, risk) in event_sets(d, B, M).items():
        if len(ix) < cfg.ev.min_events:
            continue
        Z[f'{ev}|n'] = np.array(len(ix))
        for x in ('S', 'dS'):
            for kind in ('horizons', 'intervals', 'lags'):
                r = AN.hazard_map(d, ix, x, at_risk=None if kind == 'lags' else risk, kind=kind)
                for f in ('p', 'ratio', 'excess', 'z'):
                    Z[f'{ev}|{x}|{kind}|{f}'] = r[f]
                Z[f'{ev}|{x}|{kind}|w'], Z[f'{ev}|{x}|{kind}|w_lo'] = r['w'], r['w_lo']
        j = AN.hazard_joint(d, ix, at_risk=risk)
        for f in ('p', 'ratio', 'excess', 'z'):
            Z[f'{ev}|joint|{f}'] = j[f]
        hp = AN.hazard(d, ix, at_risk=risk, x='phase')
        Z[f'{ev}|phase|excess'] = ((hp.p_onset - hp.null_mean) / hp.attrs['chance']).to_numpy(float)[:, None]
        Z[f'{ev}|phase|w'] = np.array([hp.attrs['horizon_s']])
        if has_kymo:
            for dv in (False, True):
                r = AP.hazard(d, ix, at_risk=risk, deriv=dv)
                t = f'{ev}|ap{"_d" if dv else ""}'
                Z.update({f'{t}|depth': r['depth'], f'{t}|ref_depth': r['ref_depth'], f'{t}|x': r['x'],
                          f'{t}|horizons': r['horizons_s'], f'{t}|sig': r['sig']})
    out['hazard'] = path('hazard', 'npz')
    np.savez_compressed(out['hazard'], **Z)
    # A-P signal around falls
    if has_kymo:
        sp = RF.split_rows(d, tab, kept)
        a, b = AP.triggered_stack(d, sp['with a reversal']), AP.triggered_stack(d, sp['without a reversal'])
        out['fallstack'] = path('fallstack', 'npz')
        np.savez_compressed(out['fallstack'], group=np.array(grp), A=np.concatenate([a['A'], b['A']], 0).astype('float32'),
                            with_rev=np.r_[np.ones(len(a['A']), bool), np.zeros(len(b['A']), bool)], t=a['t'], x=a['x'])
    # per-volume table for the pooled onset model
    D, n = d.D, len(d.D)
    rev = D['rev'].to_numpy(float) == 1
    last = np.maximum.accumulate(np.where(rev, np.arange(n), -1))
    on = lambda rows: np.isin(np.arange(n), np.asarray(rows, int)).astype(int)             # noqa: E731
    es = event_sets(d, B, M)
    get = lambda c: D[c].to_numpy(float) if c in D else np.full(n, np.nan)                  # noqa: E731
    Fr = pd.DataFrame(dict(worm=name, group=grp, t=D['t'].to_numpy(float), S=get('S_s'), dS=get('dS'), phase=get('phase'),
                           speed_um=get('speed_um'), vpost_up=get('vpost_up'), motion=get('motion'), rev=rev.astype(int),
                           rev_on=on(es['reversal'][0]) if 'reversal' in es else 0,
                           moving=M['moving'].astype(int) if 'moving' in M else 0,
                           mov_on=on(es['move_start'][0]) if 'move_start' in es else 0,
                           mov_off=on(es['move_stop'][0]) if 'move_stop' in es else 0,
                           tsl_s=np.where(last >= 0, (np.arange(n) - last) * d.dt, np.nan),
                           lag_s=cfg.prep.smooth_s / 2))
    out['frames'] = path('frames')
    Fr.to_csv(out['frames'], index=False)
    # motion energy: scores of every candidate formulation (notebook 19 §2f) and the scales used
    try:
        from . import motion as MO
        X = MO.explore(d)
        sc = X['base']['scale']
        out['motion'] = path('motion')
        X['diag'].reset_index().assign(worm=name, group=grp, scale_up=sc['up'], scale_speed=sc['speed_s'], scale_v=sc['v'],
                                       clip_frac=X['base']['clip_frac']).to_csv(out['motion'], index=False)
    except Exception as e:                                           # noqa: BLE001
        print(f'[sigbeh] {name}: motion-energy scores skipped ({type(e).__name__}: {e})')
    # coherence at the slow cycle
    rows = []
    for c in SD.behaviours(d, verbose=False):
        r = AN.coherence(d, c)
        if len(r['f']):
            rows.append(dict(worm=name, group=grp, column=c, behaviour=SD.info(c)['short'], period_osc=r['period_osc'],
                             coh_osc=r['coh_osc'], p_osc=r['p_osc'], phase_osc_deg=float(np.degrees(r['phase_osc'])),
                             lag_osc=r['lag_osc'], coh_max=float(r['coh'].max()), threshold=r['fwer'],
                             beyond_chance=bool(r['coh'].max() > r['fwer'])))
    out['coherence'] = path('coherence')
    pd.DataFrame(rows).to_csv(out['coherence'], index=False)
    print(f'[sigbeh] {name}: falls {int((tab.kind == "fall").sum())} '
          f'({int(((tab.kind == "fall") & ~tab.with_rev).sum())} without a reversal); pooled-analysis files written')
    return out


def load_summaries(tag: str = 'behaviours'):
    import glob
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(out_dir(), f'*_{tag}.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis sigbeh', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('summary', 'status'), default='status')
    ap.add_argument('--worm', nargs='+')
    return ap


def main(argv=None) -> int:
    from ..common.registry import ALL
    args = build_parser().parse_args(argv)
    if args.stage == 'status':
        import pandas as pd
        from . import data as SD
        st = SD.status(args.worm)
        st['summary'] = [os.path.exists(os.path.join(out_dir(), f'{n}_behaviours.csv')) for n in st.index]
        with pd.option_context('display.width', 200, 'display.max_colwidth', 80):
            print(st)
        return 0
    bad = 0
    names = args.worm or list(ALL)
    for n in names:
        try:
            run_one(n)
        except Exception as e:                                       # noqa: BLE001
            print(f'[sigbeh] {n}: skipped ({type(e).__name__}: {e})')
            bad += 1
    return 0 if bad < len(names) else 1


if __name__ == '__main__':
    raise SystemExit(main())
