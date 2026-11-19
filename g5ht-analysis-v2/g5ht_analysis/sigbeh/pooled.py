"""Across worms (notebook 19 §13): the per-worm files of ``run_sigbeh`` pooled, the worm being the unit.

Plain words
    Every statistic is computed per worm first, then averaged over worms of a group (sensor 'g5ht', control 'gfp').
    Tests across worms use SIGN FLIPS: if there were no effect, each worm's value would be as likely positive as
    negative, so the signs are flipped in every possible way and the observed mean / SEM (t) is compared with the
    flipped ones. With n worms the smallest possible two-sided p is 2 / 2^n: 4 control worms can never reach
    0.05, so for the controls read the SIZE of the effect, not its significance.

    hazard        a hazard map (bins x windows) averaged over worms; bins are each worm's own equal-count bins
    profile       the A-P hazard depth along the head, on a common µm grid
    kymo          the A-P signal around falls with / without a reversal: per-worm difference, averaged
    onset_model   one hazard regression for reversal onsets over all worms, tested on left-out worms
"""
from __future__ import annotations

import glob
import itertools
import os
import warnings

import numpy as np
import pandas as pd

from . import run_sigbeh as RUN

GROUPS = ('g5ht', 'gfp')


def _npz(tag: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(RUN.out_dir(), f'*_{tag}.npz'))):
        with np.load(f, allow_pickle=False) as z:
            out[os.path.basename(f)[:-len(f'_{tag}.npz')]] = {k: z[k] for k in z.files}
    return out


def _group(z: dict) -> str:
    return str(z['group']) if 'group' in z else '?'


def signflip(W: np.ndarray, n_max: int = 4096, seed: int = 0) -> dict:
    """W (n_worms, ...) -> mean, sem, t = mean / sem, n (worms with a finite value), fwer = 95th percentile of the
    largest |t| anywhere under sign flips (all 2^n when that is at most n_max, else n_max random ones), and
    p_min = the smallest p the number of worms allows."""
    W = np.asarray(W, float)
    n = len(W)

    def tmap(X):
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            m, k = np.nanmean(X, 0), np.isfinite(X).sum(0)
            se = np.nanstd(X, 0, ddof=1) / np.sqrt(k)
            return m, se, np.where((k >= 3) & (se > 0), m / se, np.nan), k

    m, se, t, k = tmap(W)
    if n < 3:
        return dict(mean=m, sem=se, t=t, n=k, fwer=np.nan, p_min=np.nan)
    if 2 ** n <= n_max:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice((1.0, -1.0), size=(n_max, n))
    mx = np.array([np.nanmax(np.abs(tmap(W * s.reshape((n,) + (1,) * (W.ndim - 1)))[2])) if np.isfinite(t).any()
                   else np.nan for s in signs])
    return dict(mean=m, sem=se, t=t, n=k, fwer=float(np.nanpercentile(mx, 95)), p_min=2.0 / 2 ** n)


def hazard(event: str = 'reversal', x: str = 'dS', kind: str = 'horizons', value: str = 'excess') -> dict:
    """{group: dict(worms, W (n_worms, nb, nW), mean, sem, t, n, fwer, sig)} plus 'w' (window labels, s), 'kind',
    'x', 'event'. value='excess' = (P - chance from shifted onsets) / overall P: 0 = chance, +1 = one overall
    probability more. Rows are each worm's OWN equal-count bins of x (lowest ... highest), so 'the lowest fifth'
    means the lowest fifth of that worm's values, whatever its amplitude. kind = 'horizons' | 'intervals' |
    'lags' | 'joint' (cells of S x dS/dt; x is ignored) | 'phase'."""
    key = {'joint': f'{event}|joint|{value}', 'phase': f'{event}|phase|{value}'}.get(kind, f'{event}|{x}|{kind}|{value}')
    Z = _npz('hazard')
    out = dict(kind=kind, x=x, event=event, value=value, w=None)
    for g in GROUPS:
        ws = [w for w, z in Z.items() if _group(z) == g and key in z]
        if not ws:
            continue
        shp = Z[ws[0]][key].shape
        ws = [w for w in ws if Z[w][key].shape == shp]
        W = np.array([Z[w][key] for w in ws], float)
        W[~np.isfinite(W)] = np.nan
        r = signflip(W)
        r.update(worms=ws, W=W, sig=np.abs(r['t']) > r['fwer'] if np.isfinite(r['fwer']) else np.zeros(shp, bool))
        out[g] = r
        wk = key.rsplit('|', 1)[0] + '|w'
        if out['w'] is None and wk in Z[ws[0]]:
            out['w'], out['w_lo'] = Z[ws[0]][wk], Z[ws[0]].get(wk + '_lo')
    return out


def profile(event: str = 'reversal', deriv: bool = False, horizon_s: float = 10.0, step_um: float = 6.5) -> dict:
    """The A-P hazard depth (ap.hazard) along the head, per worm, on a common grid over the positions every worm
    has. {group: dict(worms, W (n_worms, nx), ref (n_worms,) the same for S, mean, sem, t, fwer, sig)}, x, horizon_s."""
    Z = _npz('hazard')
    tag = f'{event}|ap{"_d" if deriv else ""}'
    have = {w: z for w, z in Z.items() if f'{tag}|depth' in z}
    out = dict(event=event, deriv=deriv, horizon_s=horizon_s, x=np.array([]))
    if not have:
        return out
    lo, hi = max(z[f'{tag}|x'].min() for z in have.values()), min(z[f'{tag}|x'].max() for z in have.values())
    x = np.arange(lo, hi + 1e-6, step_um)
    out['x'] = x
    for g in GROUPS:
        ws = [w for w, z in have.items() if _group(z) == g]
        if not ws:
            continue
        W, ref = [], []
        for w in ws:
            z = have[w]
            h = int(np.argmin(np.abs(z[f'{tag}|horizons'] - horizon_s)))
            W.append(np.interp(x, z[f'{tag}|x'], z[f'{tag}|depth'][h]))
            ref.append(float(z[f'{tag}|ref_depth'][h]))
        r = signflip(np.array(W))
        r.update(worms=ws, W=np.array(W), ref=np.array(ref),
                 sig=np.abs(r['t']) > r['fwer'] if np.isfinite(r['fwer']) else np.zeros(len(x), bool))
        out[g] = r
    return out


def kymo(min_n: int = 2, n_perm: int = 500, step_um: float = 6.5, step_s: float = 1.0, seed: int = 0) -> dict:
    """The A-P signal around falls with and without a reversal, pooled.

    Per worm with at least ``min_n`` falls in each class: mean map with, mean map without, their difference, all
    interpolated to a common (position, time) grid. Per group: the mean over worms of each (mean_with, mean_without,
    diff). Null: the with / without labels are shuffled WITHIN each worm and the pooled difference recomputed;
    z = diff / SD of the shuffled ones, fwer = 95th percentile of the largest |z| on a shuffled map.
    {group: dict(worms, n_with, n_without, mean_with, mean_without, diff, z, fwer, per_worm (n_worms, B, L))}, t, x.
    'counts' = DataFrame of every worm's number of falls with / without (also the worms left out)."""
    from scipy.interpolate import interp1d
    Z = _npz('fallstack')
    rows = [dict(worm=w, group=_group(z), n_with=int(z['with_rev'].sum()), n_without=int((~z['with_rev']).sum()))
            for w, z in Z.items()]
    out = dict(counts=pd.DataFrame(rows), t=np.array([]), x=np.array([]))
    use = {w: z for w, z in Z.items() if z['with_rev'].sum() >= min_n and (~z['with_rev']).sum() >= min_n}
    if not use:
        return out
    x = np.arange(max(z['x'].min() for z in use.values()), min(z['x'].max() for z in use.values()) + 1e-6, step_um)
    t = np.arange(max(z['t'].min() for z in use.values()), min(z['t'].max() for z in use.values()) + 1e-6, step_s)
    out.update(t=t, x=x)
    rng = np.random.default_rng(seed)

    def diff_of(A, lab):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            a, b = np.nanmean(A[lab], 0).T, np.nanmean(A[~lab], 0).T
        return a, b, a - b

    for g in GROUPS:
        ws = [w for w, z in use.items() if _group(z) == g]
        if not ws:
            continue
        stacks = []
        for w in ws:
            z = use[w]
            A = interp1d(z['x'], z['A'].astype(float), axis=2, bounds_error=False)(x)
            A = interp1d(z['t'], A, axis=1, bounds_error=False)(t)
            stacks.append((A, z['with_rev'].astype(bool)))
        per = [diff_of(A, lab) for A, lab in stacks]
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            d_obs = np.nanmean([p[2] for p in per], 0)
            null = np.array([np.nanmean([diff_of(A, rng.permutation(lab))[2] for A, lab in stacks], 0)
                             for _ in range(n_perm)])
            sd = np.nanstd(null, 0)
            sd = np.where(sd > 0, sd, np.nan)
            out[g] = dict(worms=ws, n_with=[int(l.sum()) for _, l in stacks], n_without=[int((~l).sum()) for _, l in stacks],
                          mean_with=np.nanmean([p[0] for p in per], 0), mean_without=np.nanmean([p[1] for p in per], 0),
                          diff=d_obs, z=d_obs / sd, per_worm=np.array([p[2] for p in per]),
                          fwer=float(np.nanpercentile(np.nanmax(np.abs(null / sd), axis=(1, 2)), 95)))
    return out


# ----------------------------------------------------------------------------- one model for reversal onsets
MODELS = {'+ S': ('S',), '+ dS/dt': ('dS',), '+ S and dS/dt': ('S', 'dS'), '+ phase': ('ph_sin', 'ph_cos'),
          '+ speed': ('speed',), '+ movement': ('vpost',), '+ motion energy': ('motion',),
          '+ all': ('S', 'dS', 'ph_sin', 'ph_cos', 'speed', 'vpost', 'motion')}


def frames(lag_s: float | None = None, onset: str = 'rev_on', tsl_cap_s: float = 120.0) -> pd.DataFrame:
    """The per-volume table the model is fitted on: one row per volume in which an onset could happen (the worm is
    not reversing). y = an onset in the NEXT volume. Covariates are taken ``lag_s`` earlier (default: the
    lag each worm's file recommends = half the smoothing window of S, so that no covariate contains the future):
    S, dS, ph_sin, ph_cos (slow-cycle phase), speed, vpost (upper envelope of v_posture), motion (motion energy), tsl (s since the last
    reversal ended, capped), rate (logit of the worm's own onset probability per volume)."""
    fs = sorted(glob.glob(os.path.join(RUN.out_dir(), '*_frames.csv')))
    out = []
    for f in fs:
        D = pd.read_csv(f)
        dt = float(np.nanmedian(np.diff(D.t)))
        k = int(round((float(D.lag_s.iloc[0]) if lag_s is None else lag_s) / dt))
        y = np.r_[D[onset].to_numpy(float)[1:], np.nan]
        sh = lambda c: D[c].shift(k).to_numpy(float)                                   # noqa: E731
        X = pd.DataFrame(dict(worm=D.worm, group=D.group, t=D.t, y=y, S=sh('S'), dS=sh('dS'),
                              ph_sin=np.sin(sh('phase')), ph_cos=np.cos(sh('phase')), speed=sh('speed_um'),
                              vpost=sh('vpost_up'), motion=sh('motion') if 'motion' in D else np.nan, tsl=np.minimum(D.tsl_s.fillna(tsl_cap_s), tsl_cap_s)))
        X = X[(D.rev == 0).to_numpy()]
        X = X[np.isfinite(X.y)]
        p = float(np.clip(X.y.mean(), 1e-4, 0.5)) if len(X) else np.nan
        X['rate'] = np.log(p / (1 - p))
        out.append(X)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def onset_model(F: pd.DataFrame | None = None, models: dict | None = None, C: float = 1.0) -> pd.DataFrame:
    """Does the signal predict WHEN a reversal starts, in worms the model has never seen?

    Model: logistic regression for 'a reversal starts in the next volume', over volumes where the worm is not
    reversing. The BASE model knows only the worm's own overall reversal rate and the time since its last reversal
    (a smooth curve: reversals have their own rhythm). Each other model adds covariates to the base (``MODELS``).
    Test: fit on all worms of a group but one, predict the left-out worm, and score the log-likelihood of its
    actual onsets. dbits = (score - score of the base model) in bits per onset: > 0 means the covariate makes the
    left-out worm's onsets more predictable, 0 = no help, < 0 = it hurts (overfitting to the other worms).
    One row per group, model and left-out worm: n_onsets, n_volumes, dbits. Volumes with a missing covariate of a
    model are dropped for that model AND its base, so each dbits compares like with like."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    F = frames() if F is None else F
    models = models or MODELS
    rows = []
    if F.empty:
        return pd.DataFrame(rows)

    def design(D, cols, spl):
        return np.column_stack([D[['rate']].to_numpy(float), spl.transform(D[['tsl']].to_numpy(float))]
                               + [D[list(cols)].to_numpy(float)] * bool(cols))

    def loglik(Dtr, Dte, cols):
        spl = SplineTransformer(n_knots=5, degree=3, extrapolation='constant').fit(Dtr[['tsl']].to_numpy(float))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        m.fit(design(Dtr, cols, spl), Dtr.y.to_numpy(int))
        p = np.clip(m.predict_proba(design(Dte, cols, spl))[:, 1], 1e-9, 1 - 1e-9)
        y = Dte.y.to_numpy(float)
        return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())

    for g, G in F.groupby('group'):
        worms = [w for w, D in G.groupby('worm') if D.y.sum() >= 3]
        if len(worms) < 3:
            continue
        for name, cols in models.items():
            ok = G[np.isfinite(G[list(cols) + ['tsl', 'rate']]).all(axis=1) & G.worm.isin(worms)]
            if ok.y.sum() < 10 or not all(np.nanstd(ok[c]) > 0 for c in cols):
                continue
            for w in worms:
                te, tr = ok[ok.worm == w], ok[ok.worm != w]
                if te.y.sum() < 1 or tr.y.sum() < 5:
                    continue
                rows.append(dict(group=g, model=name, worm=w, n_onsets=int(te.y.sum()), n_volumes=len(te),
                                 dbits=(loglik(tr, te, cols) - loglik(tr, te, ())) / te.y.sum() / np.log(2)))
    return pd.DataFrame(rows)


def onset_summary(T: pd.DataFrame) -> pd.DataFrame:
    """Per group and model: worms, mean and SEM of dbits, how many worms improved, and the sign-flip p (two-sided)."""
    rows = []
    for (g, m), b in (T.groupby(['group', 'model'], sort=False) if len(T) else ()):
        v = b.dbits.to_numpy(float)
        n = len(v)
        if 2 ** n <= 4096:
            signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        else:
            signs = np.random.default_rng(0).choice((1.0, -1.0), size=(4096, n))
        null = np.abs((signs * v[None]).mean(1))
        rows.append(dict(group=g, model=m, worms=n, mean_dbits=v.mean(), sem=v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                         improved=f'{int((v > 0).sum())}/{n}', p=float((null >= abs(v.mean()) - 1e-12).mean())))
    return pd.DataFrame(rows)
