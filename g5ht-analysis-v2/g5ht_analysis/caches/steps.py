"""Every cache that notebooks 15-23 and 25 need, as one ordered list of steps (notebook 24).

    STEPS                     the steps, in dependency order (each a ``Step``)
    Ctx(...)                  what to build for: worms, flow worms and settings, QC section
    status(ctx)               one row per step: how many items are ok / stale / missing
    detail(key, ctx)          one row per item of a step
    run(key, ctx, force=False, heavy=False)    build what is missing or stale; one failing item does not stop the rest
    run_all(ctx, ...)         every step in order
    require_compute()         refuse to run on a login node
    behaviour(ctx)            per worm: does the recording have behaviour, and the command that makes it
    submit_behaviour(ctx)     submit the NIR pipeline + the signal stage of preprocessing for the worms that need it

A step builds one kind of file for each of its items (a worm, a flow worm, a recording, a (model, K) pair, or one
thing for all worms). An item is
    ok       its outputs exist and are newer than its inputs
    stale    an input is newer than an output (the product was re-preprocessed, an upstream cache was rebuilt), or
             the cache was made with other settings (flow, nerve-ring band)
    missing  an output does not exist
    blocked  it cannot be built yet: something this module does not make is missing (a nerve-ring band made by
             hand; the behaviour of the recording, which comes from the NIR pipeline of g5ht-processing). The
             ``why`` column of ``detail`` says what.
"Newer than its inputs" is judged by file times, so rebuilding an upstream cache marks everything downstream stale
even when its content did not change: that is on purpose.

Hand-made files are never built here: encounter labels (g5ht-processing), the A-P points of notebook 22 and the
nerve-ring bands and rings of notebook 23.
"""
from __future__ import annotations

import datetime as _dt
import os
import time
from dataclasses import dataclass, field, replace as dataclasses_replace

FLOW_SETTINGS_NB20 = dict(sigma_xy=0.1, sigma_d=1.0, erode_px=1, lowpass_hz=0.2, denoise='rate')
SOURCE_SETTINGS_NB21 = dict(ridge=1e-2, sigma_w_t=8.0, sigma_w_xy=5.0, ident_min=0.05)


# ----------------------------------------------------------------------------- context
@dataclass
class Ctx:
    worms: tuple = ()                       # () = every worm of worms.csv
    flow_worms: tuple = ()                  # () = the flow worms of worms.csv (column ``flow``)
    flow_settings: dict = field(default_factory=lambda: dict(FLOW_SETTINGS_NB20))     # flow.* of notebook 20
    source_settings: dict = field(default_factory=lambda: dict(SOURCE_SETTINGS_NB21))  # SourceCfg of notebook 21
    qc_section: str = 'PREPROCESS'          # recordings of notebook 25
    qc_datasets: tuple = ()                 # () = the whole section
    log: object = print

    def names(self) -> list:
        from ..common.registry import ALL
        unknown = [w for w in self.worms if w not in ALL]
        if unknown:
            raise KeyError(f'not in worms.csv: {unknown}')
        return list(self.worms) or list(ALL)

    def flow_names(self) -> list:
        from ..common.registry import FLOW_WORMS
        return list(self.flow_worms) or [w for w in FLOW_WORMS if not self.worms or w in self.worms]

    def flow_cfg(self, worm):
        from ..flowdyn.config import Config
        return Config().with_(load=dict(worm=worm, signal='dRR0'), flow=dict(self.flow_settings))

    def source_cfg(self):
        from ..flowdyn import source as SO
        return SO.SourceCfg(**self.source_settings)

    def qc_cfg(self):
        from ..recqc.config import Config
        return Config().with_(load=dict(section=self.qc_section, datasets=tuple(self.qc_datasets)))

    def states_cfg(self):
        from ..states.config import Config
        return Config()


def on_compute_node() -> bool:
    return bool(os.environ.get('SLURM_JOB_ID'))


def require_compute(allow_login: bool = False):
    """Raise on a login node (no Slurm job) unless ``allow_login``."""
    if not on_compute_node() and not allow_login:
        raise RuntimeError('this is a login node (no Slurm job): building caches here is not allowed. Open the '
                           'notebook on a compute node (an interactive Slurm job), or set ALLOW_LOGIN = True for '
                           'the status tables only.')


# ----------------------------------------------------------------------------- small helpers
def _nd2(w):
    from ..common.registry import ALL
    return ALL[w].nd2


def _ds(w, *parts):
    return os.path.join(os.path.splitext(_nd2(w))[0], *parts)


def _cache(study, *parts):
    from ..common.paths import cache_dir
    return os.path.join(cache_dir(study), *parts)


def product_time(nd2: str):
    """When the preprocessed product was written (its ``created_at``), as a timestamp; None when unreadable."""
    from ..common.usable import fingerprint
    at = fingerprint(nd2).get('preprocessed_at')
    try:
        return _dt.datetime.fromisoformat(at).timestamp() if at else None
    except ValueError:
        return None


def _mtime(p):
    return os.path.getmtime(p) if isinstance(p, str) and os.path.exists(p) else None


def _times(items) -> list:
    """Timestamps of a mixed list of paths and timestamps (missing ones dropped)."""
    out = []
    for x in items:
        t = _mtime(x) if isinstance(x, str) else x
        if t is not None:
            out.append(float(t))
    return out


def _nir(w) -> list:
    from ..kinematics.data import nir_files
    return list(nir_files(_nd2(w)))


def _kin(w):
    from ..kinematics.data import kin_path
    return kin_path(w)


def _basis(arc=None):
    from ..kinematics import basis as B
    return B.path(arc)


# ----------------------------------------------------------------------------- steps
@dataclass
class Step:
    key: str
    title: str
    notebooks: str                      # which notebooks need it
    items: object                       # fn(ctx) -> list of items (None = one thing for everything)
    outputs: object                     # fn(item, ctx) -> [paths]
    inputs: object                      # fn(item, ctx) -> [paths or timestamps]
    build: object                       # fn(item, ctx)
    state: object = None                # fn(item, ctx) -> 'ok' | 'stale' | 'missing' | 'blocked' | None (= use file times)
    heavy: bool = False                 # too long to run inside a notebook by default (Slurm command in ``slurm``)
    optional: bool = False              # not built unless asked: the behaviour states of notebook 17, and exports
                                        # that nothing reads
    needs: object = None                # fn(item, ctx) -> '' or the reason the item cannot be built (-> blocked)
    external: bool = False              # made by another package (g5ht-processing): reported here, never built here
    blocked_why: str = ''               # the reason shown when ``state`` returns 'blocked'
    slurm: str = ''                     # the equivalent command line
    note: str = ''
    cost: str = ''                      # rough time per item

    def why(self, item, ctx) -> str:
        """Why the item is blocked ('' when it is not)."""
        if self.needs is not None:
            r = self.needs(item, ctx)
            if r:
                return r
        if self.state is not None and self.state(item, ctx) == 'blocked':
            return self.blocked_why or 'a prerequisite is missing'
        return ''

    def item_state(self, item, ctx) -> str:
        if self.needs is not None and self.needs(item, ctx):
            return 'blocked'
        if self.state is not None:
            s = self.state(item, ctx)
            if s is not None:
                return s
        outs = self.outputs(item, ctx)
        if not outs or any(not os.path.exists(p) for p in outs):
            return 'missing'
        new_in = _times(self.inputs(item, ctx))
        old_out = min(os.path.getmtime(p) for p in outs)
        return 'stale' if new_in and max(new_in) > old_out + 1.0 else 'ok'


def _worms(ctx):
    return ctx.names()


def _once(ctx):
    return [None]


# ---- 0 behaviour of the recording (made by g5ht-processing, only reported here)
def _raw_nir(w) -> str:
    """The raw NIR recording the NIR pipeline reads: ``<date folder>/<dataset>.h5``."""
    return _ds(w) + '.h5'


def _raw_nir_lookalike(w) -> list:
    """Raw NIR files in the same folder whose name differs from the expected one only in the date (a typo made at
    acquisition would hide the file from the pipeline)."""
    import glob
    exp = _raw_nir(w)
    d, name = os.path.split(exp)
    if not name.startswith('date-') or '_' not in name:
        return []
    return sorted(q for q in glob.glob(os.path.join(d, 'date-*_' + name.split('_', 1)[1])) if q != exp)


def _g5ht(step: str, w: str, extra: str = '') -> str:
    return f'g5ht slurm {step} --nd2 {_nd2(w)}' + (f' {extra}' if extra else '')


def beh_state(w: str) -> dict:
    """Does the recording of worm ``w`` have behaviour? Returns ``state`` ('ok' | 'missing' | 'blocked'), the four
    things looked at (``raw``: the raw NIR file, ``nir``: the NIR results, ``sync``, ``product``: the behaviour
    arrays inside the preprocessed product), ``why`` and ``fix`` (the commands, in order)."""
    rez, sync = _nir(w)
    has = dict(raw=os.path.exists(_raw_nir(w)), nir=os.path.exists(rez), sync=os.path.exists(sync),
               product=os.path.isdir(_ds(w, 'preprocess', 'preprocessed.zarr', 'beh_velocity')))
    out = dict(has, state='ok', why='', fix='')
    sig = _g5ht('preprocess', w, '-- --stages signal')
    if has['nir'] and has['sync']:
        if not has['product']:
            out.update(state='missing', why='the NIR results exist but the product was preprocessed without them',
                       fix=sig)
        return out
    if has['raw']:
        out.update(state='missing', why='the NIR pipeline has not been run on this recording',
                   fix=_g5ht('nir', w) + '   # then: ' + sig)
        return out
    look = _raw_nir_lookalike(w)
    why = f'no raw NIR file ({os.path.basename(_raw_nir(w))} is not in the date folder)'
    if look:
        why += '; a file with another date in its name is there: ' + ', '.join(os.path.basename(q) for q in look)
        fix = (f'if it is this recording: ln -s {look[0]} {_raw_nir(w)}   # then: ' + _g5ht('nir', w)
               + '   # then: ' + sig)
    else:
        fix = 'none: no NIR video was saved for this recording, so it has no behaviour'
    out.update(state='blocked', why=why, fix=fix)
    return out


def _s_beh(w, ctx):
    return beh_state(w)['state']


def _needs_nir(w, ctx) -> str:
    """Reason a step that reads the NIR results cannot be built for this worm ('' = it can)."""
    b = beh_state(w)
    return '' if b['nir'] and b['sync'] else 'no behaviour: ' + b['why']


def _needs_beh(w, ctx) -> str:
    """Reason a step that needs behaviour inside the product cannot be built for this worm ('' = it can)."""
    b = beh_state(w)
    return '' if b['state'] == 'ok' else 'no behaviour: ' + b['why']


def behaviour(ctx: Ctx | None = None):
    """One row per worm: the raw NIR file, the NIR results, the sync file, behaviour inside the product, the state
    and, when something is missing, why and the command that makes it."""
    import pandas as pd
    ctx = ctx or Ctx()
    mark = lambda v: 'ok' if v else 'MISSING'
    rows = []
    for w in ctx.names():
        b = beh_state(w)
        rows.append({'worm': w, 'raw NIR file': mark(b['raw']) if b['raw'] or not b['nir'] else 'not needed',
                     'NIR results': mark(b['nir']), 'sync': mark(b['sync']), 'in product': mark(b['product']),
                     'state': b['state'], 'why': b['why'], 'to do': b['fix']})
    return pd.DataFrame(rows).set_index('worm')


def _g5ht_exe() -> str:
    import shutil
    import sys
    exe = os.path.join(os.path.dirname(sys.executable), 'g5ht')
    exe = exe if os.path.exists(exe) else shutil.which('g5ht')
    if not exe:
        raise RuntimeError('the g5ht command (g5ht-processing) is not installed in this environment')
    return exe


def submit_behaviour(ctx: Ctx | None = None, dry_run: bool = True, items=None) -> dict:
    """Submit, for every worm whose behaviour is 'missing', the Slurm jobs that make it: the NIR pipeline (GPU,
    up to 3 h) when the NIR results are missing, then the signal stage of preprocessing (waits for the first job),
    which writes the behaviour into the product. ``dry_run=True`` only prints what would be submitted. Blocked
    worms (no raw NIR file) are listed and skipped. Returns {worm: 'submitted (jobs ...)' | 'would submit: ...' |
    'ok' | 'blocked: ...' | 'FAILED: ...'}.

    Submitting is light and works from any node. The signal stage rewrites the product, so afterwards every cache
    of that worm is stale (rebuild them with this module) and a saved usable decision asks to be looked at again."""
    import re
    import subprocess
    ctx = ctx or Ctx()
    out = {}
    for w in ctx.names():
        if items is not None and w not in items:
            continue
        b = beh_state(w)
        if b['state'] == 'ok':
            out[w] = 'ok'
            continue
        if b['state'] == 'blocked':
            out[w] = 'blocked: ' + b['why']
            ctx.log(f'[beh] {w}: {out[w]}')
            continue
        chain = ([] if b['nir'] and b['sync'] else [('nir', [])]) + [('preprocess', ['--', '--stages', 'signal'])]
        if dry_run:
            out[w] = 'would submit: ' + ' -> '.join(k + (' (signal stage)' if k == 'preprocess' else '') for k, _ in chain)
            ctx.log(f'[beh] {w}: {out[w]}')
            continue
        jobs, after = [], None
        try:
            for step, extra in chain:
                cmd = [_g5ht_exe(), 'slurm', step, '--nd2', _nd2(w)] + (['--after', after] if after else []) + extra
                r = subprocess.run(cmd, capture_output=True, text=True)
                m = re.search(r'Submitted batch job (\d+)', r.stdout + r.stderr)
                if r.returncode != 0 or not m:
                    raise RuntimeError(f"'{' '.join(cmd[1:])}' did not submit: {(r.stderr or r.stdout).strip()[-300:]}")
                after = m.group(1)
                jobs.append(f'{step} {after}')
            out[w] = 'submitted (jobs: ' + ', '.join(jobs) + ')'
        except Exception as e:  # noqa: BLE001  (one worm must not stop the rest)
            out[w] = f'FAILED: {type(e).__name__}: {e}' + (f' (already submitted: {jobs})' if jobs else '')
        ctx.log(f'[beh] {w}: {out[w]}')
    if not any(v != 'ok' for v in out.values()):
        ctx.log('[beh] every worm has behaviour: nothing to submit')
    return out


def _b_beh(w, ctx):
    raise RuntimeError('made by g5ht-processing: ' + beh_state(w)['fix'])


# ---- 1 worm tables
def _b_worms(w, ctx):
    from ..common.prepare import build_cache
    build_cache(w)


# ---- 2-3 kinematics
def _b_kin(w, ctx):
    from ..kinematics import data as KD
    KD.extract(w)


def _b_basis(_, ctx):
    from ..common.registry import ALL
    from ..kinematics import basis as B
    from ..kinematics.config import KinCfg
    B.fit([w for w in ALL if os.path.exists(_kin(w))], KinCfg())


# ---- 4 states
def _st_names(ctx):
    from ..common.registry import ALL
    return [w for w in ALL if os.path.exists(_kin(w))]


def _b_st_basis(_, ctx):
    from ..kinematics import basis as B
    cfg = ctx.states_cfg()
    B.fit(_st_names(ctx), cfg.feat_cfg().kin)


def _b_st_features(_, ctx):
    from ..states import features as FT
    FT.build(_st_names(ctx), ctx.states_cfg())


def _st_fits(ctx):
    """(model, K) pairs: the fits that exist on disk; for a model without any fit, the configured grid. So a
    grid that was deliberately run with fewer K for one model is not reported as missing."""
    from ..states import model as MD
    mc = ctx.states_cfg().model
    out = []
    for m in mc.models:
        have = [int(k) for k in sorted(set(mc.k_range) | set(range(2, 21))) if os.path.exists(MD.fit_path(m, int(k)))]
        out += [(m, k) for k in (have or [int(k) for k in mc.k_range])]
    return out


def _b_st_fit(item, ctx):
    from ..states import features as FT, model as MD
    MD.fit_k(item[0], item[1], ctx.states_cfg(), FT.Features())


def _o_st_decode(_, ctx):
    from ..states import model as MD
    return [MD.model_path(m) for m in ctx.states_cfg().model.models] + [MD.worm_path(w) for w in _st_names(ctx)]


def _b_st_decode(_, ctx):
    from ..states import features as FT, model as MD
    cfg = ctx.states_cfg()
    F = FT.Features()
    MD.select(cfg, None)
    for n in F.worms:
        MD.decode(n, cfg, F, None)


def _b_st_summary(w, ctx):
    from ..states import evoke as EV
    EV.save_summary(w, ctx.states_cfg())


def _st_path(kind, *a):
    from ..states import evoke as EV, features as FT, model as MD
    return {'features': FT.path, 'fit': MD.fit_path, 'worm': MD.worm_path, 'summary': EV.summary_path}[kind](*a)


# ---- 5 sigbeh
def _b_sigbeh(w, ctx):
    from ..sigbeh import run_sigbeh as RS
    RS.run_one(w)


# ---- 6 flow
def _flow_path(w):
    from ..flowdyn import data as DA
    return DA.flow_path(w, 'dRR0')


def flow_params_on_disk(w) -> dict | None:
    """The flow.* settings stored in a worm's flow cache (None when there is none), read without loading the flow."""
    import numpy as np
    p = _flow_path(w)
    if not os.path.exists(p):
        return None
    out = {}
    with np.load(p, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith('params.'):
                v = z[k]
                out[k[7:].split('#')[0]] = (v.item() if v.dtype.kind in 'biuf' else str(v)) if v.ndim == 0 else v.tolist()
    return out


def flow_settings_differ(w, ctx) -> dict:
    """{setting: (in the cache, wanted)} for every flow setting of the cache that differs from ``ctx.flow_settings``."""
    import numpy as np
    have = flow_params_on_disk(w)
    if have is None:
        return {}
    have.setdefault('lowpass_hz', 0.0)
    have.setdefault('denoise', 'none')
    want = ctx.flow_cfg(w).flow_params()
    bad = {}
    for k, v in want.items():
        h = have.get(k)
        if isinstance(v, str):
            same = h == v
        elif h is None:
            same = k.startswith('denoise_') or k == 'lowpass_order'      # options added later: absent = default / off
        else:
            try:
                same = bool(np.allclose(np.asarray(h, float), np.asarray(v, float)))
            except (TypeError, ValueError):
                same = False
        if not same:
            bad[k] = (h, v)
    return bad


def _s_flow(w, ctx):
    if not os.path.exists(_flow_path(w)):
        return 'missing'
    return 'stale' if flow_settings_differ(w, ctx) else None


def _b_flow(w, ctx):
    from ..flowdyn import run_flowdyn as RUN
    RUN.estimate(ctx.flow_cfg(w), log=ctx.log)


def _flow_BA(w, ctx):
    from ..flowdyn import data as DA, run_flowdyn as RUN
    cfg = ctx.flow_cfg(w)
    B = DA.load_flow(cfg)
    return B, RUN.analyze(B, cfg, log=ctx.log), cfg


def _b_flow_an(w, ctx):
    from ..flowdyn import run_flowdyn as RUN
    B, A, _ = _flow_BA(w, ctx)
    RUN.export(B, A)


def _b_flow_decay(w, ctx):
    from ..flowdyn import decay as DK
    B, A, cfg = _flow_BA(w, ctx)
    DK.export(B, DK.analyze(B, A, cfg))


def _b_flow_source(w, ctx):
    from ..flowdyn import source as SO
    B, A, cfg = _flow_BA(w, ctx)
    SO.analyze(B, A, cfg, ctx.source_cfg(), log=ctx.log)


# ---- 7-8 common frames
def _b_apalign(w, ctx):
    from ..apalign import config as AC, data as AD
    AD.load_anatomy(w, AC.Config().with_(load=dict(recompute=True)))


def _nr():
    from ..nralign import config as NC, data as ND
    return ND, NC.Config()


def _s_xworm(w, ctx):
    from ..xworm import channels as CH
    from ..xworm.config import Config
    return CH.state(w, Config())


def _b_xworm(w, ctx):
    from ..xworm import channels as CH
    from ..xworm.config import Config
    CH.extract(w, Config(), verbose=False)


def _s_nralign(w, ctx):
    ND, cfg = _nr()
    try:
        s = ND.cache_state(w, cfg)
    except ValueError:
        return 'blocked'
    return 'blocked' if s == 'no band' else s


def _b_nralign(w, ctx):
    ND, cfg = _nr()
    ND.extract(w, cfg.with_(load=dict(recompute=True)))


# ---- 9 recording QC
def _qc_recs(ctx) -> dict:
    """{dataset name: Rec} of the QC section (read once per Ctx)."""
    from ..recqc import data as QD
    if getattr(ctx, '_qc_recs', None) is None:
        ctx._qc_recs = {r.name: r for r in QD.recordings(ctx.qc_cfg())}
    return ctx._qc_recs


def _qc_items(ctx):
    return list(_qc_recs(ctx))


def _qc_rec(name, ctx):
    from ..recqc import data as QD
    return _qc_recs(ctx)[name], ctx.qc_cfg(), QD


def _s_qc(name, ctx):
    r, cfg, QD = _qc_rec(name, ctx)
    if QD._product_state(r)[0] in ('missing', 'legacy'):
        return 'blocked'
    return QD.cache_state(r, cfg)


def _b_qc(name, ctx):
    r, cfg, QD = _qc_rec(name, ctx)
    QD.build(r, cfg.with_(load=dict(recompute=True)), verbose=False)


# ---- optional exports
def _b_g1d(w, ctx):
    from ..global1d import run_global1d as RG
    from ..global1d.config import Config
    RG.run_one(w, Config(), os.path.dirname(_cache('global1d', 'x')))


def _b_nose(w, ctx):
    from ..nose import config as NCf, data as ND
    d = ND.load(NCf.Config().with_(load=dict(worm=w)))
    ND.save(d.extra['nose'])


STEPS = [
    Step('beh', 'behaviour of the recording (g5ht-processing)', '15-21', _worms, lambda w, c: [], lambda w, c: [],
         _b_beh, state=_s_beh, external=True, cost='Slurm: up to 3 h (GPU) + 1 h',
         blocked_why='no raw NIR file for this recording',
         slurm='g5ht slurm nir --nd2 <recording>   # then: g5ht slurm preprocess --nd2 <recording> -- --stages signal',
         note='NIR results + behaviour arrays inside the product. Not built here: submit_behaviour(ctx) submits the '
              'jobs. blocked = no raw NIR file, so the worm cannot enter any behaviour analysis'),
    Step('worms', 'worm tables', '15-21', _worms, lambda w, c: [_cache('worms', f'{w}.npz')],
         lambda w, c: [product_time(_nd2(w))], _b_worms, needs=_needs_beh, cost='~10 s',
         slurm='g5ht-analysis slurm normalization --stage cache --all-worms',
         note='per-volume table of each worm after the encounter (S, velocity, kymograph): the base of 15-21'),
    Step('kin', 'kinematics, 20 Hz', '16-19, 25', _worms, lambda w, c: [_kin(w)],
         lambda w, c: _nir(w) + [product_time(_nd2(w))], _b_kin, needs=_needs_nir, cost='15 s - minutes (cold disk)',
         slurm='g5ht-analysis slurm kinematics --stage extract --all-worms',
         note='centrelines, keypoints, speed read once from the NIR results; needs NIR format 2'),
    Step('basis', 'pooled eigenworms', '16-19, 25', _once, lambda _, c: [_basis()],
         lambda _, c: [_kin(w) for w in c.names()], _b_basis, cost='~1 min',
         slurm='g5ht-analysis slurm kinematics --stage basis', note='one posture basis for all worms (v_posture)'),
    Step('st_basis', 'states: eigenworms of the feature stretch', '17', _once,
         lambda _, c: [_basis(c.states_cfg().feat.arc_um)], lambda _, c: [_kin(w) for w in _st_names(c)], _b_st_basis,
         cost='~1 min', slurm='g5ht-analysis slurm states --stage basis', optional=True),
    Step('st_features', 'states: features', '17', _once, lambda _, c: [_st_path('features')],
         lambda _, c: [_basis(c.states_cfg().feat.arc_um)] + [_kin(w) for w in _st_names(c)], _b_st_features,
         cost='a few min', slurm='g5ht-analysis slurm states --stage features', optional=True),
    Step('st_fit', 'states: HMM fits', '17', _st_fits, lambda it, c: [_st_path('fit', *it)],
         lambda it, c: [_st_path('features')], _b_st_fit, heavy=True, cost='minutes each, ~30 fits (parallel on Slurm)',
         slurm='g5ht-analysis slurm states --stage fit',
         note='one fit per (model, number of states), with cross-validation. Slurm runs them in parallel; here they '
              'run one after the other. Refits the (model, K) pairs already on disk; add K values on the command line', optional=True),
    Step('st_decode', 'states: choose K, classify every worm', '17', _once, _o_st_decode,
         lambda _, c: [_st_path('features')] + [_st_path('fit', *it) for it in _st_fits(c)], _b_st_decode,
         cost='~1 min', slurm='g5ht-analysis slurm states --stage decode', optional=True),
    Step('st_summary', 'states: per-worm summaries', '17', _worms, lambda w, c: [_st_path('summary', w)],
         lambda w, c: [_st_path('worm', w), _cache('worms', f'{w}.npz')], _b_st_summary, needs=_needs_beh,
         cost='~1 min',
         slurm='g5ht-analysis slurm states --stage summary', optional=True),
    Step('sigbeh', 'signal vs behaviour summaries', '19', _worms,
         lambda w, c: [os.path.join(_cache('sigbeh', 'summary'), f'{w}_{k}.csv') for k in ('behaviours', 'events', 'signal')],
         lambda w, c: [_cache('worms', f'{w}.npz'), _kin(w), _basis()], _b_sigbeh, needs=_needs_beh, cost='~1 min',
         slurm='g5ht-analysis slurm sigbeh --stage summary --all-worms',
         note='cross-worm tables of notebook 19 (per-worm analyses are computed in the notebook)'),
    Step('flow', 'flow fields', '20, 21', lambda c: c.flow_names(), lambda w, c: [_flow_path(w)],
         lambda w, c: [product_time(_nd2(w))], _b_flow, state=_s_flow, cost='~2 min',
         slurm='g5ht-analysis slurm flowdyn --stage estimate -- --set flow.<name>=<value> ...',
         note='one cache per worm, tied to the flow settings: other settings = stale'),
    Step('flow_an', 'flow: events, models, tables', '20', lambda c: c.flow_names(),
         lambda w, c: [_cache('flowdyn', f'{w}_summary.csv')],     # (the models file is reused while its key matches)
         lambda w, c: [_flow_path(w)], _b_flow_an, cost='a few min',
         slurm='g5ht-analysis slurm flowdyn --stage analyze'),
    Step('flow_decay', 'flow: decays', '20 (section 13)', lambda c: c.flow_names(),
         lambda w, c: [_cache('flowdyn', f'{w}_decays.csv')], lambda w, c: [_flow_path(w)], _b_flow_decay,
         cost='~1 min', note='no command-line equivalent'),
    Step('flow_source', 'flow with a rate term (fit)', '21', lambda c: c.flow_names(),
         lambda w, c: [_cache('flowdyn', f'{w}_source.npz')], lambda w, c: [_flow_path(w)], _b_flow_source,
         cost='~2 min', note='fitted with the SourceCfg of notebook 21 (the command line uses other settings)'),
    Step('apalign', 'A-P anatomy images', '22', _worms, lambda w, c: [_cache('apalign', f'{w}_anat.npz')],
         lambda w, c: [product_time(_nd2(w))], _b_apalign, cost='~2 s',
         note='also built on first use in notebook 22'),
    Step('nralign', 'nerve-ring signal sections', '23', _worms, lambda w, c: [_cache('nralign', f'{w}_xsec.npz')],
         lambda w, c: [], _b_nralign, state=_s_nralign, cost='~10 s', blocked_why='no band saved in notebook 23',
         slurm='g5ht-analysis slurm nralign --stage extract --all-worms',
         note='needs the band saved in notebook 23 (blocked = no band yet)'),
    Step('recqc', 'recording QC caches', '25', _qc_items, lambda n, c: [], lambda n, c: [], _b_qc, state=_s_qc,
         blocked_why='no preprocessed product (or an old one)',
         cost='~5 s', slurm='g5ht-analysis slurm recqc --stage build',
         note='every recording of the section, registered or not (blocked = no usable product)'),
    Step('xworm', 'GFP and RFP alone (A-P, A-P x D-V, ring section)', '26', _worms,
         lambda w, c: [_cache('xworm', f'{w}_chan.npz')], lambda w, c: [], _b_xworm, state=_s_xworm, optional=True,
         cost='~1 min', slurm='g5ht-analysis slurm xworm --stage extract --all-worms',
         note="only for notebook 26 with load.signal = 'gfp' or 'rfp'; reads the stage-A cache (~4 GB per worm)"),
    Step('g1d', 'global-signal event tables (export)', '15', _worms,
         lambda w, c: [_cache('global1d', f'{w}_zigzag.csv')], lambda w, c: [_cache('worms', f'{w}.npz')], _b_g1d,
         needs=_needs_beh, optional=True, cost='~5 s', slurm='g5ht-analysis slurm global1d --stage events --all-worms',
         note='nothing reads it: notebook 15 computes in memory'),
    Step('nose', 'nose bending (export)', '18', _worms, lambda w, c: [_cache('nose', f'{w}.npz')],
         lambda w, c: [_kin(w), _basis()], _b_nose, needs=_needs_nir, optional=True, cost='~20 s',
         note='nothing reads it: nose bending is computed from the kinematics cache on load'),
]
BY_KEY = {s.key: s for s in STEPS}


# ----------------------------------------------------------------------------- status and running
def _label(item) -> str:
    return 'all' if item is None else '_k'.join(str(x) for x in item) if isinstance(item, tuple) else str(item)


def detail(key: str, ctx: Ctx | None = None):
    """One row per item of a step: its state and its output files."""
    import pandas as pd
    ctx = ctx or Ctx()
    s = BY_KEY[key]
    rows = []
    for it in s.items(ctx):
        try:
            st = s.item_state(it, ctx)
        except Exception as e:  # noqa: BLE001
            st = f'error: {type(e).__name__}: {e}'
        outs = s.outputs(it, ctx)
        why = ''
        if st == 'blocked':
            try:
                why = s.why(it, ctx)
            except Exception as e:  # noqa: BLE001
                why = f'{type(e).__name__}: {e}'
        elif st == 'missing' and s.external:
            why = beh_state(it)['why'] + ' -> ' + beh_state(it)['fix']
        rows.append({'item': _label(it), 'state': st, 'output': os.path.basename(outs[0]) if outs else '', 'why': why})
    return pd.DataFrame(rows).set_index('item')


def status(ctx: Ctx | None = None, keys=None):
    """One row per step: which notebooks need it, how many items are ok / stale / missing / blocked, and whether
    the notebook builds it by default."""
    import pandas as pd
    ctx = ctx or Ctx()
    rows = []
    for s in STEPS:
        if keys and s.key not in keys:
            continue
        try:
            st = list(detail(s.key, ctx)['state'])
        except Exception as e:  # noqa: BLE001
            st = [f'error: {e}']
        n = {k: sum(x == k for x in st) for k in ('ok', 'stale', 'missing', 'blocked')}
        err = sum(str(x).startswith('error') for x in st)
        todo = n['stale'] + n['missing']
        rows.append({'step': s.key, 'what': s.title, 'notebooks': s.notebooks, 'items': len(st), **n, 'errors': err,
                     'to do': todo, 'kind': ('g5ht-processing' if s.external else 'optional' if s.optional
                                             else 'Slurm' if s.heavy else 'here'),
                     'time per item': s.cost})
    return pd.DataFrame(rows).set_index('step')


def style_status(df):
    def col(v):
        return 'color: #b2182b; font-weight: bold' if isinstance(v, (int, float)) and v > 0 else ''
    cols = [c for c in ('stale', 'missing', 'errors', 'to do') if c in df]
    return df.style.map(col, subset=cols)


def run(key: str, ctx: Ctx | None = None, force: bool = False, heavy: bool = False, items=None,
        allow_login: bool = False) -> dict:
    """Build the items of step ``key`` that are missing or stale (``force``: all of them). Returns
    {item: 'built (12 s)' | 'ok' | 'blocked' | 'FAILED: ...'}. A heavy step only runs with ``heavy=True``;
    otherwise its Slurm command is printed."""
    ctx = ctx or Ctx()
    s = BY_KEY[key]
    if s.external:                       # made by g5ht-processing: say what is missing, build nothing
        out = {}
        for it in s.items(ctx):
            if items is not None and _label(it) not in {str(x) for x in items}:
                continue
            b = beh_state(it)
            out[_label(it)] = 'ok' if b['state'] == 'ok' else f"{b['state']}: {b['why']}"
            if b['state'] != 'ok':
                ctx.log(f"[{key}] {_label(it)}: {b['state']}: {b['why']}\n      -> {b['fix']}")
        n = {k: sum(v.startswith(k) for v in out.values()) for k in ('ok', 'missing', 'blocked')}
        ctx.log(f"[{key}] {s.title}: {n['ok']} ok, {n['missing']} to make with g5ht-processing "
                f"(submit_behaviour), {n['blocked']} blocked")
        return out
    if s.heavy and not heavy:
        ctx.log(f'[{key}] {s.title}: too long to run here by default ({s.cost}). Submit it:\n    {s.slurm}\n'
                f'  (or call run({key!r}, ctx, heavy=True) to run it in this session)')
        return {}
    require_compute(allow_login)
    out = {}
    its = [it for it in s.items(ctx) if items is None or _label(it) in {str(x) for x in items} or it in items]
    for it in its:
        lab = _label(it)
        try:
            st = s.item_state(it, ctx)
        except Exception as e:  # noqa: BLE001
            st = 'missing'
            ctx.log(f'[{key}] {lab}: state unknown ({type(e).__name__}: {e}); building')
        if st == 'blocked':
            try:
                why = s.why(it, ctx)
            except Exception:  # noqa: BLE001
                why = ''
            out[lab] = 'blocked' + (f': {why}' if why else '')
            ctx.log(f'[{key}] {lab}: {out[lab]}')
            continue
        if st == 'ok' and not force:
            out[lab] = 'ok'
            continue
        t0 = time.time()
        try:
            s.build(it, ctx)
            out[lab] = f'built ({time.time() - t0:.0f} s)'
        except Exception as e:  # noqa: BLE001  (one bad worm must not stop the rest)
            out[lab] = f'FAILED: {type(e).__name__}: {e}'
        ctx.log(f'[{key}] {lab}: {out[lab]}')
    n = {k: sum(v.startswith(k) for v in out.values()) for k in ('built', 'ok', 'blocked', 'FAILED')}
    ctx.log(f"[{key}] {s.title}: {n['built']} built, {n['ok']} already up to date, {n['blocked']} blocked, "
            f"{n['FAILED']} failed")
    return out


def run_all(ctx: Ctx | None = None, force: bool = False, heavy: bool = False, optional: bool = False,
            keys=None, allow_login: bool = False) -> dict:
    """Every step in order (``keys`` narrows it). Optional exports only with ``optional=True``."""
    ctx = ctx or Ctx()
    out = {}
    for s in STEPS:
        if keys and s.key not in keys:
            continue
        if s.optional and not optional and not keys:
            continue
        out[s.key] = run(s.key, ctx, force=force, heavy=heavy, allow_login=allow_login)
    return out


def prerequisites(ctx: Ctx | None = None):
    """What must exist before anything here can be built, per worm: the preprocessed product, the NIR results
    (format 2) and the hand-made files (encounter label, A-P points, nerve-ring band)."""
    import pandas as pd
    from ..common.usable import fingerprint
    ctx = ctx or Ctx()
    rows = []
    for w in ctx.names():
        fp = fingerprint(_nd2(w))
        rez, sync = _nir(w)
        rows.append({'worm': w, 'product': fp.get('schema') or 'MISSING', 'preprocessed_at': fp.get('preprocessed_at') or '',
                     'nir': 'MISSING' if not os.path.exists(rez) else f"format {fp.get('nir_format')}",
                     'sync': 'ok' if os.path.exists(sync) else 'MISSING',
                     'encounter label': 'ok' if fp.get('encounter_volume') is not None else 'none',
                     'A-P points (nb 22)': 'ok' if os.path.exists(_ds(w, 'landmarks', 'ap_landmarks.json')) else 'none',
                     'ring band (nb 23)': 'ok' if os.path.exists(_ds(w, 'landmarks', 'nr_landmarks.json')) else 'none'})
    return pd.DataFrame(rows).set_index('worm')
