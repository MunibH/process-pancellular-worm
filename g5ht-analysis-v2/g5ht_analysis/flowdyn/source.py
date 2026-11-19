"""Flow with a gain / loss term: separating transport from change in place inside the estimator (notebook 21).

The plain estimator (``estimate``) fits brightness constancy, S_t + u·∇S = 0, so signal that brightens or dims in
place is reported as motion. Here the same windowed least-squares fit gets extra regressors:

    'bc'     S_t + u·∇S = 0                        the plain estimator (reference)
    'mult'   S_t + u·∇S = m · (S − b)              a rate m (1/s) of gain (+) / loss (−) proportional to the signal
                                                   above its floor b: first-order decay is m = −λ
    'add'    S_t + u·∇S = c                        a source c (signal / s) that is uniform over the window
    'both'   S_t + u·∇S = m · (S − b) + c

u, m and c are constant over the window (σ_t frames × σ_xy px), exactly as u already was.

Why 'mult' is the natural one. For a conserved quantity carried by a flow and lost at rate λ,
S_t + ∇·(S u) = −λ S, i.e. S_t + u·∇S = −(λ + ∇·u) S. So with the multiplicative term u is the transport velocity
and m = −(λ + ∇·u): the decay rate is λ = −m − ∇·u (``decay_rate``).

What makes it identifiable, and when it is not. The fit separates "moving" from "changing in place" only if, over the
window, the amplitude S − b is not proportional to the gradient ∇S (and, for 'add', if ∇S is not constant). That
holds around a peak or wherever the profile is curved; it fails on a pure exponential flank and where the window is
small against the structure. ``ident`` (smallest eigenvalue of the correlation matrix of the regressors over the
window, 0 … 1) measures it per voxel, and estimates below ``SourceCfg.ident_min`` are dropped.

Variance partition (``r2_*``). Per window, the share of the windowed S_t² explained by the rate terms alone
(u = 0: "kinetics only"), by flow alone (the plain estimator) and by both; hence what flow adds beyond kinetics
(``uniq_flow``), what the rate adds beyond flow (``uniq_rate``) and what either could explain (``shared``).

Limits that no extra term removes: m and c are assumed smooth over the window, so a source with sharp spatial
structure (a point release) is still partly read as flow near its edge; and a signal with no spatial gradient
carries no information about motion at all.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import estimate as E
from . import project as P
from .config import PX_UM, Config, FlowCfg

MODELS = ('bc', 'mult', 'add', 'both')
EXTRAS = {'bc': (), 'mult': ('m',), 'add': ('c',), 'both': ('m', 'c')}


@dataclass
class SourceCfg:
    models: tuple = ('mult',)          # models fitted besides 'bc' ('mult', 'add', 'both')
    floor_pct: float = 2.0             # b(p): this percentile over time of the smoothed signal
    ident_min: float = 0.02            # estimates are kept where ident ≥ this
    sigma_w_t: float | None = None     # window of the generalised fit (None: the plain estimator's)
    sigma_w_xy: float | None = None
    ridge: float = 1e-3


def _nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def floor_map(X: np.ndarray, ok: np.ndarray, pct: float = 2.0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(X[np.asarray(ok, bool)], pct, axis=0)


def _solve_sym(M: np.ndarray, b: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Ridge solve of (N, n, n) systems; lam (n,) is added to the diagonal."""
    n = M.shape[-1]
    return np.linalg.solve(M + np.diag(lam)[None], b[..., None])[..., 0] if n else np.zeros(b.shape)


def _expl(M, b, sol):
    """Energy explained by a solution: 2 b·s − sᵀ M s (= b·s at the least-squares optimum)."""
    return 2 * np.einsum('ni,ni->n', b, sol) - np.einsum('ni,nij,nj->n', sol, M, sol)


def solve(inp: dict, fc: FlowCfg | None = None, model: str = 'mult', sc: SourceCfg | None = None, floor=None,
          tau: float | None = None) -> dict:
    """The generalised local fit on a prepared input (``estimate.prepare``), centred filters.

    Returns (T, H, W) float32 maps, NaN where there is no estimate: u_x, u_y (µm/s), m (1/s) and / or c (signal / s),
    cls (2 full flow, 1 along the gradient only, 0 none), ident, r2_full, r2_flow, r2_rate, uniq_flow, uniq_rate,
    shared; plus tau and the floor used."""
    fc = FlowCfg() if fc is None else fc
    sc = SourceCfg() if sc is None else sc
    extras = EXTRAS[model]
    st = fc.sigma_w_t if sc.sigma_w_t is None else sc.sigma_w_t
    sxy = fc.sigma_w_xy if sc.sigma_w_xy is None else sc.sigma_w_xy
    der = E.derivatives(inp, fc.sigma_d, False)
    if tau is None:
        tau = (fc.grad_mult * E.noise_gradient_rms(inp, fc.sigma_d)) ** 2
    if floor is None:
        floor = floor_map(inp['X'], inp['ok'], sc.floor_pct)
    floor = np.nan_to_num(np.asarray(floor, np.float32))
    w = der['w'] * inp['gate']
    den = E._window(w, st, sxy, False)
    good = den >= fc.min_cov
    sel = good & inp['mask'][None] & inp['ok'][:, None, None]
    inv = np.where(good, 1.0 / np.maximum(den, 1e-12), 0.0).astype(np.float32)

    def mom(A):
        return (E._window(A * w, st, sxy, False) * inv)[sel]

    It = der['It']
    regs = [der['Ix'], der['Iy']]
    scales = [1.0, 1.0]
    if 'm' in extras:
        A = der['I'] - floor[None]
        s = float(np.sqrt(np.mean(A[sel] ** 2))) or 1.0
        g = float(np.sqrt(np.mean(der['Ix'][sel] ** 2))) or 1.0
        regs.append(-(A * (g / s)))                    # S_t + u·∇S − m A = 0  → regressor −A, scaled like a gradient
        scales.append(g / s)
    if 'c' in extras:
        g = float(np.sqrt(np.mean(der['Ix'][sel] ** 2))) or 1.0
        regs.append(np.full(It.shape, -g, np.float32))
        scales.append(g)
    n = len(regs)
    N = int(sel.sum())
    M = np.empty((N, n, n), np.float64)
    b = np.empty((N, n), np.float64)
    for i in range(n):
        for j in range(i, n):
            M[:, i, j] = M[:, j, i] = mom(regs[i] * regs[j])
        b[:, i] = -mom(regs[i] * It)
    tt = mom(It * It).astype(np.float64)
    del der, regs
    # spatial classes, as in the plain estimator
    a_, b_, d_ = M[:, 0, 0], M[:, 0, 1], M[:, 1, 1]
    h = 0.5 * (a_ + d_)
    r = np.sqrt(np.maximum(0.25 * (a_ - d_) ** 2 + b_ ** 2, 0))
    l1, l2 = h + r, np.maximum(h - r, 0)
    ex = np.where(np.abs(b_) > 1e-12, b_, np.where(a_ >= d_, 1.0, 0.0))
    ey = np.where(np.abs(b_) > 1e-12, l1 - a_, np.where(a_ >= d_, 0.0, 1.0))
    nrm = np.maximum(np.hypot(ex, ey), 1e-12)
    ex, ey = ex / nrm, ey / nrm
    cls = np.where(l2 > tau, 2, np.where(l1 > tau, 1, 0)).astype(np.int8)
    lam0 = sc.ridge * float(np.mean(a_ + d_)) if N else 1e-6
    lam = np.full(n, lam0)
    # full solve (class 2) and the solve with the spatial part reduced to the gradient direction (class 1)
    full = _solve_sym(M, b, lam)
    Em = np.zeros((N, n, n - 1))
    Em[:, 0, 0], Em[:, 1, 0] = ex, ey
    for k in range(n - 2):
        Em[:, 2 + k, 1 + k] = 1.0
    Mr = np.einsum('nji,njk,nkl->nil', Em, M, Em)
    br = np.einsum('nji,nj->ni', Em, b)
    red = np.einsum('nij,nj->ni', Em, _solve_sym(Mr, br, lam[:n - 1]))
    sol = np.where((cls == 2)[:, None], full, np.where((cls == 1)[:, None], red, np.nan))
    # identifiability: smallest eigenvalue of the regressor correlation matrix (of the system actually solved)
    ident = np.ones(N)
    if n > 2:
        dg = np.sqrt(np.maximum(np.einsum('nii->ni', M), 1e-30))
        ident = np.linalg.eigvalsh(M / (dg[:, :, None] * dg[:, None, :]))[:, 0]
        dr = np.sqrt(np.maximum(np.einsum('nii->ni', Mr), 1e-30))
        ir = np.linalg.eigvalsh(Mr / (dr[:, :, None] * dr[:, None, :]))[:, 0]
        ident = np.where(cls == 2, ident, np.where(cls == 1, ir, 0.0))
    # nested fits: flow only (plain estimator) and rate only (u = 0)
    s0 = np.nan_to_num(sol)
    e_full = _expl(M, b, s0)
    f2 = _solve_sym(M[:, :2, :2], b[:, :2], lam[:2])
    s_ = (ex * b[:, 0] + ey * b[:, 1]) / np.maximum(ex * ex * (a_ + lam0) + 2 * ex * ey * b_ + ey * ey * (d_ + lam0), 1e-30)
    fl = np.where((cls == 2)[:, None], f2, np.where((cls == 1)[:, None], np.stack([s_ * ex, s_ * ey], 1), 0.0))
    e_flow = _expl(M[:, :2, :2], b[:, :2], fl)
    e_rate = _expl(M[:, 2:, 2:], b[:, 2:], _solve_sym(M[:, 2:, 2:], b[:, 2:], lam[2:])) if n > 2 else np.zeros(N)
    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = {k: np.where(tt > 0, v / tt, np.nan) for k, v in (('full', e_full), ('flow', e_flow), ('rate', e_rate))}
    okv = (cls > 0) & (ident >= (sc.ident_min if n > 2 else -1))

    def out_map(v, keep=okv, dtype=np.float32):
        o = np.full(sel.shape, np.nan, np.float32)
        o[sel] = np.where(keep, v, np.nan)
        return o.astype(dtype)
    f = PX_UM / inp['dt']
    out = dict(model=model, u_x=out_map(sol[:, 0] * f), u_y=out_map(sol[:, 1] * f), tau=float(tau), floor=floor,
               ident=out_map(ident, cls > 0), r2_full=out_map(r2['full'], cls > 0), r2_flow=out_map(r2['flow'], cls > 0),
               r2_rate=out_map(r2['rate'], cls > 0))
    c = np.zeros(sel.shape, np.int8)
    c[sel] = np.where(okv, cls, 0)
    out['cls'] = c
    k = 2
    if 'm' in extras:
        out['m'] = out_map(sol[:, k] * scales[k] / inp['dt'])
        k += 1
    if 'c' in extras:
        out['c'] = out_map(sol[:, k] * scales[k] / inp['dt'])
    out['uniq_flow'] = out['r2_full'] - out['r2_rate']
    out['uniq_rate'] = out['r2_full'] - out['r2_flow']
    out['shared'] = out['r2_flow'] + out['r2_rate'] - out['r2_full']
    return out


def decay_rate(F: dict) -> np.ndarray:
    """λ = −m − ∇·u (1/s): the loss rate of a conserved signal carried by u. NaN where either is missing."""
    return (-F['m'] - P.divergence(F['u_x'], F['u_y'])).astype(np.float32)


# ----------------------------------------------------------------------------- bundles and caches
def _inp_of(B: dict, cfg: Config) -> dict:
    from dataclasses import replace
    inp = E.prepare(B['X'], B['dt'], replace(cfg.flow, sigma_xy=0.0, lowpass_hz=0.0, denoise='none'), frame_ok=B['ok'], support=B['support'],
                    levels=(B['s_lo'], B['s_hi']))
    inp['mask'], inp['noise'], inp['sigma_xy'] = B['mask'], B['noise'], cfg.flow.sigma_xy
    inp['lowpass_hz'], inp['lowpass_order'] = float(cfg.flow.lowpass_hz or 0.0), int(cfg.flow.lowpass_order)
    return inp


def fit(B: dict, cfg: Config | None = None, sc: SourceCfg | None = None, log=print) -> dict:
    """Every model of ``sc.models`` (and 'bc') on a flow bundle: {model: solve() dict}, sharing the floor and τ."""
    import time
    cfg = Config() if cfg is None else cfg
    sc = SourceCfg() if sc is None else sc
    inp = _inp_of(B, cfg)
    floor = floor_map(B['X'], B['ok'], sc.floor_pct)
    out = {}
    for mdl in ('bc',) + tuple(m for m in sc.models if m != 'bc'):
        t0 = time.time()
        out[mdl] = solve(inp, cfg.flow, mdl, sc, floor=floor, tau=B.get('tau'))
        if log:
            log(f"[flowdyn.source] {mdl}: estimates on {np.isfinite(out[mdl]['u_x'])[:, B['mask']].mean():.1%} of the head ({time.time() - t0:.0f} s)")
    return out


def src_path(worm: str, cache: str | None = None) -> str:
    import os
    from ..common.paths import cache_dir
    from .data import STUDY
    return os.path.join(cache or cache_dir(STUDY), f'{worm}_source.npz')


def save(G: dict, B: dict, cfg: Config, sc: SourceCfg, path: str | None = None) -> str:
    from dataclasses import asdict
    from ..common.io import save_npz
    path = path or src_path(B['name'])
    out = dict(params=repr(sorted(cfg.flow_params().items())) + repr(sorted(asdict(sc).items())), models=','.join(G))
    for k, F in G.items():
        out[k] = {kk: (v.astype(np.float16) if isinstance(v, np.ndarray) and v.dtype.kind == 'f' and v.ndim == 3 else v)
                  for kk, v in F.items()}
    save_npz(out, path)
    return path


def load(B: dict, cfg: Config, sc: SourceCfg, path: str | None = None) -> dict | None:
    """The cached fits if they exist and were made with these parameters, else None."""
    import os
    from dataclasses import asdict
    from ..common.io import load_npz
    path = path or src_path(B['name'])
    if not os.path.exists(path):
        return None
    z = load_npz(path)
    if z.get('params') != repr(sorted(cfg.flow_params().items())) + repr(sorted(asdict(sc).items())):
        return None
    G = {}
    for k in z['models'].split(','):
        G[k] = {kk: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype.kind == 'f' else v) for kk, v in z[k].items()}
    return G


def fit_cached(B: dict, cfg: Config, sc: SourceCfg | None = None, cache: bool = True, log=print) -> dict:
    sc = SourceCfg() if sc is None else sc
    G = load(B, cfg, sc) if cache else None
    if G is None:
        G = fit(B, cfg, sc, log)
        if cache and not B['name'].startswith('synthetic'):
            p = save(G, B, cfg, sc)
            if log:
                log(f'[flowdyn.source] -> {p}')
    return G


# ----------------------------------------------------------------------------- summaries
def kymos(B: dict, F: dict, cfg: Config | None = None) -> dict:
    """A-P × time kymographs of one fit: ux, uy, div, m and / or c, lam (= −m − div u), the variance shares, S."""
    cfg = Config() if cfg is None else cfg
    m = B['mask']
    K = dict(x=B['x_um'], y=B['y_um'], t=B['t'], ux=P.ap_kymo(F['u_x'], m), uy=P.ap_kymo(F['u_y'], m),
             div=P.ap_kymo(P.divergence(F['u_x'], F['u_y']), m), S=P.ap_kymo(B['X'], m))
    K['S'][~B['ok']] = np.nan
    for k in ('m', 'c', 'ident', 'r2_full', 'r2_flow', 'r2_rate', 'uniq_flow', 'uniq_rate', 'shared'):
        if k in F:
            K[k] = P.ap_kymo(F[k], m)
    if 'm' in F:
        K['lam'] = P.ap_kymo(decay_rate(F), m)
    return K


def partition(G: dict, B: dict, EV: dict, models=None) -> pd.DataFrame:
    """Energy-weighted variance partition over the rise frames, the fall frames and the whole recording, per model:
    what the rate terms alone explain, what flow alone explains, both, and the unique shares. Weighted by the
    windowed S_t² (so strong changes count more), over voxels with an estimate."""
    ev = EV['used']
    sets = {'all': np.flatnonzero(B['ok'])}
    for kind in ('rise', 'fall'):
        e = ev[ev.kind == kind]
        if len(e):
            sets[f'{kind}s'] = np.unique(np.concatenate([np.arange(int(a.f0), int(a.f1) + 1) for a in e.itertuples()]))
    rows = []
    for mdl in (models or [k for k in G if k != 'bc']):
        F = G[mdl]
        for name, fr in sets.items():
            ok = np.isfinite(F['r2_full'][fr]) & np.isfinite(F['r2_flow'][fr]) & np.isfinite(F['r2_rate'][fr])
            if not ok.any():
                continue
            # the windowed energy is not stored; weight by |It|² proxy = 1 (unweighted median) and the mean
            g = lambda k: F[k][fr][ok]                                         # noqa: E731
            rows.append(dict(model=mdl, frames=name, n_frames=len(fr), rate_only=float(np.median(g('r2_rate'))),
                             flow_only=float(np.median(g('r2_flow'))), both=float(np.median(g('r2_full'))),
                             uniq_flow=float(np.median(g('uniq_flow'))), uniq_rate=float(np.median(g('uniq_rate'))),
                             shared=float(np.median(g('shared'))), ident=float(np.nanmedian(F['ident'][fr][ok]))))
    return pd.DataFrame(rows)


def event_flow(G: dict, B: dict, A: dict, cfg: Config | None = None) -> pd.DataFrame:
    """Per model: what is left of the source / sink pattern. For rises and for the sink window of falls: RMS of the
    u_x kymograph, the mean jump across the source / sink found by the plain estimator (u_x behind − in front, over
    ± step_um; + = source-like, − = sink-like), net u_x, and the median rate m."""
    cfg = Config() if cfg is None else cfg
    w = max(2, int(round(cfg.release.step_um / PX_UM)))
    rows = []
    for mdl, F in G.items():
        K = kymos(B, F, cfg)
        x = K['x']
        for kind, T, f1c in (('rise', A['R'], 'f1'), ('fall', A['F'], 'fw')):
            jumps, rms, net, ms = [], [], [], []
            for e in T.itertuples():
                sl = slice(int(e.f0), int(getattr(e, f1c)) + 1)
                u = _nanmean(K['ux'][sl], 0)
                rms.append(np.sqrt(_nanmean(K['ux'][sl] ** 2)))
                net.append(_nanmean(K['ux'][sl]))
                if 'm' in K:
                    ms.append(np.nanmedian(K['m'][sl]) if np.isfinite(K['m'][sl]).any() else np.nan)
                if np.isfinite(e.x_flow):
                    i = int(np.argmin(np.abs(x - e.x_flow)))
                    jumps.append(_nanmean(u[i + 1:i + 1 + w]) - _nanmean(u[max(0, i - w):i]))
            rows.append(dict(model=mdl, kind=kind, n=len(T), rms_ux=float(_nanmean(rms)) if rms else np.nan,
                             jump=float(_nanmean(jumps)) if jumps else np.nan, net_ux=float(_nanmean(net)) if net else np.nan,
                             m_median=float(_nanmean(ms)) if ms else np.nan))
    return pd.DataFrame(rows)


def rate_profile(B: dict, F: dict, falls: pd.DataFrame, fcol: str = 'f1', coarse: int = 6) -> dict:
    """−m and λ = −m − ∇·u against A-P position, median over the frames of each fall (coarse bins): dict(x,
    neg_m (E, B), lam (E, B)). Comparable with the per-position log-slope rates of ``kinetics.fall_rates``."""
    from .kinetics import coarsen
    K = kymos(B, F)
    nm, lm = [], []
    for e in falls.itertuples():
        sl = slice(int(e.f0), int(getattr(e, fcol)) + 1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            nm.append(np.nanmedian(-K['m'][sl], 0))
            lm.append(np.nanmedian(K['lam'][sl], 0))
    nm, xc = coarsen(np.asarray(nm), K['x'], coarse)
    lm, _ = coarsen(np.asarray(lm), K['x'], coarse)
    return dict(x=xc, neg_m=nm, lam=lm)


# ----------------------------------------------------------------------------- no-transport control and validation
def model_alias(B: dict, A: dict, cfg: Config, sc: SourceCfg | None = None, models=('separable', 'local_cv'),
                fit_model: str = 'mult', cache: bool = True, log=print) -> dict:
    """The generalised fit on the no-transport model movies of ``kinetics.model_movies``: the flow that is left when
    nothing moves ({model: kymos}). 'separable' has one shared time course (the rate term should remove everything);
    'local_cv' has the measured, position-dependent decay rates, so what it leaves is the leak of rate *gradients*
    into flow, the known limit of a rate that is assumed uniform over the window."""
    import os
    import time
    from dataclasses import asdict
    from ..common.io import load_npz, save_npz
    from . import kinetics as KI
    sc = SourceCfg() if sc is None else sc
    EV = A['EV']
    key = dict(ids=','.join(EV['used']['id']), fit_model=fit_model, models=','.join(models),
               params=repr(sorted(cfg.flow_params().items())) + repr(sorted(asdict(sc).items())) + repr(cfg.kin))
    p = src_path(B['name']).replace('_source.npz', '_source_models.npz')
    if cache and os.path.exists(p):
        z = load_npz(p)
        if all(z.get(k) == v for k, v in key.items()):
            return z['km']
    t0 = time.time()
    M = KI.model_movies(B, EV, cfg.kin, models=models, PR=A.get('PR'))
    M.pop('_windows')
    floor = floor_map(B['X'], B['ok'], sc.floor_pct)
    out = {}
    for k, mov in M.items():
        Bm = dict(B, X=mov)
        F = solve(_inp_of(Bm, cfg), cfg.flow, fit_model, sc, floor=floor, tau=B.get('tau'))
        out[k] = {kk: v for kk, v in kymos(Bm, F, cfg).items() if kk in ('ux', 'uy', 'div', 'm', 'lam', 'S', 'x', 't')}
    if log:
        log(f'[flowdyn.source] no-transport models through the {fit_model} fit: {time.time() - t0:.0f} s')
    if cache and not B['name'].startswith('synthetic'):
        save_npz(dict(key, km=out), p)
    return out


def analyze(B: dict, A: dict, cfg: Config | None = None, sc: SourceCfg | None = None, cache: bool = True, log=print) -> dict:
    """Everything notebook 21 plots, from a flow bundle and its notebook-20 analysis ``A`` (run_flowdyn.analyze):

    G          {model: fit}          K   {model: kymographs}
    part       variance partition over rises / falls / all frames
    EF         what is left of the source / sink pattern per model (event_flow)
    RP         −m(x) and λ(x) = −m − ∇·u per fall (rate_profile), to set against A['FRc']
    KA, cmpA   the 'mult' fit on the no-transport movies, and how much of the measured 'mult' u_x they reproduce
    netA       net u_x during rises / falls: measured ('mult') against those no-transport controls"""
    from . import kinetics as KI
    cfg = Config() if cfg is None else cfg
    sc = SourceCfg() if sc is None else sc
    G = fit_cached(B, cfg, sc, cache, log)
    K = {k: kymos(B, F, cfg) for k, F in G.items()}
    S = dict(G=G, K=K, sc=sc, part=partition(G, B, A['EV']), EF=event_flow(G, B, A, cfg))
    ev = A['EV']['used']
    if 'mult' in G:
        S['RP'] = rate_profile(B, G['mult'], ev[ev.kind == 'fall'], coarse=cfg.kin.coarse)
        if len(ev):
            S['KA'] = model_alias(B, A, cfg, sc, cache=cache, log=log)
            win = A['windows'] if len(A.get('windows', [])) else pd.DataFrame([dict(kind=e.kind, id=e.id, f0=int(e.f0), f1=int(e.f1)) for e in ev.itertuples()])
            S['cmpA'] = KI.compare(K['mult'], S['KA'], win)
            S['netA'] = KI.net_flow(K['mult'], S['KA'], win)
    return S


def validate(cfg: Config | None = None, sc: SourceCfg | None = None, T: int = 400,
             kinds=('translate', 'stationary_bump', 'baseline_shift', 'hetero_decay', 'true_contraction')) -> tuple:
    """The fits on the synthetic ground truth. Returns (table, runs): one row per movie × model × phase with the RMS
    of the u_x kymograph against the RMS of the true velocity, the fitted rate against the true one, and (for the
    movies with real motion) the correlation and slope of fitted against true u_x(x); runs = {kind: (B, G, EV)}."""
    from . import data as DA
    from . import synthetic as SY
    cfg = Config() if cfg is None else cfg
    sc = SourceCfg(models=('mult', 'add')) if sc is None else sc
    rows, runs = [], {}
    for kind in kinds:
        B = SY.bundle(kind, cfg, T=T)
        tr = B['truth']
        G = fit(B, cfg, sc, log=None)
        px = np.arange(B['x_um'].size)
        if kind == 'translate':
            EV, phases = None, {'all': np.arange(40, T - 40)}
            u_true = {'all': np.full(px.size, tr['v_um_s'])}
            m_true = {'all': 0.0}
        else:
            EV = DA.events_from_trace(B, cfg)
            ev = EV['used']
            phases = {k: np.concatenate([np.arange(e.f0 + 3, e.f1 - 2) for e in ev[ev.kind == k].itertuples()]) for k in ('rise', 'fall')}
            zero = np.zeros(px.size)
            u_true = {'rise': zero, 'fall': zero}
            lam = 1.0 / 14.0
            m_true = {'rise': np.nan, 'fall': -lam}
            if kind == 'hetero_decay':
                m_true['fall'] = -float(np.median(tr['lam']))
            if kind == 'true_contraction':
                u_true['fall'] = -tr['k'] * (px - tr['x_sink_px']) * PX_UM
                m_true['fall'] = -(lam - tr['k'])                   # m = −(λ + ∇·u), ∇·u = −k
        runs[kind] = (B, G, EV)
        for mdl, F in G.items():
            Km = kymos(B, F, cfg)
            for ph, fr in phases.items():
                ux = Km['ux'][fr]
                prof = np.nanmedian(ux, 0) if np.isfinite(ux).any() else np.full(px.size, np.nan)
                ok = np.isfinite(prof)
                ut = u_true[ph]
                r = dict(movie=kind, model=mdl, phase=ph, rms_ux=float(np.sqrt(_nanmean(ux ** 2))),
                         true_rms_ux=float(np.sqrt(np.mean(ut[ok] ** 2))) if ok.any() else np.nan,
                         err_ux=float(np.sqrt(np.mean((prof[ok] - ut[ok]) ** 2))) if ok.any() else np.nan,
                         m=float(np.nanmedian(Km['m'][fr])) if 'm' in Km and np.isfinite(Km['m'][fr]).any() else np.nan,
                         m_true=m_true[ph] if 'm' in Km else np.nan)
                if np.std(ut[ok]) > 0 and ok.sum() > 5:
                    r['r_true'] = float(np.corrcoef(prof[ok], ut[ok])[0, 1])
                    r['slope_true'] = float(np.polyfit(ut[ok], prof[ok], 1)[0])
                if 'lam' in Km and kind == 'true_contraction' and ph == 'fall':
                    r['lam'], r['lam_true'] = float(np.nanmedian(Km['lam'][fr])), 1.0 / 14.0
                rows.append(r)
    return pd.DataFrame(rows), runs
