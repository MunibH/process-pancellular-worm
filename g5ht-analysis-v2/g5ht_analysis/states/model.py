"""Behaviour states: a Gaussian hidden Markov model per feature set, fitted on all worms together.

Plain words
    A hidden Markov model (HMM) assumes the worm is, at every frame, in one of K states. Each state has its own
    typical feature values (a multivariate Gaussian: a mean and a covariance), and a probability of staying or
    switching to each other state at the next frame. Nothing tells the model what the states should be: it finds
    the K clusters of feature values, and the switching probabilities, that make the recorded sequences most likely.
    A Gaussian mixture model (GMM) is the same without the switching probabilities: every frame is classified on
    its own, so labels flicker more. It is fitted as a baseline to show what the time structure adds.

    Three models (model.models): 'loco' (travel + posture + curvature behind the head), 'head' (head + nose
    blocks), 'joint' (everything). Every frame gets one loco state AND one head state; 'joint' gives one label.

    How many states? Worms are split into folds; the model is fitted on the others and the log-likelihood per frame
    of the held-out worms is recorded for each K. More states always fit a little better on this much data, so the
    automatic choice takes the smallest K after which adding a state gains less than model.gain_min of the total
    gain, capped at model.k_max_auto. model.k_loco / k_head / k_joint fix it by hand.

    States are ordered (loco, joint: by mean velocity, most reverse first; head: by head + nose bending speed) and
    given a suggested name from their mean features (``name_states``). The names are suggestions.

Files (cache/states)
    fits/<model>_k<K>.npz     held-out log-likelihood per fold, the full fit, the GMM baseline, seed agreement
    model_<model>.npz         the chosen fit: K, startprob, transmat, means, covars, cols, order, names, K curve
    <worm>.npz                20 Hz: <model>_state (-1 = not classified), <model>_post (N, K), <model>_gmm; t
"""
from __future__ import annotations

import io
import json
import os
import warnings

import numpy as np
import pandas as pd

from ..kinematics import posture as P
from ..kinematics.posture import runs
from . import features as FT

MODELS = ('loco', 'head', 'nose', 'joint')
PALETTES = {'loco': ['#b2182b', '#ef8a62', '#bdbdbd', '#878787', '#a6dba0', '#1b7837', '#762a83', '#c2a5cf',
                     '#8c510a', '#35978f'],
            'head': ['#d9d9d9', '#9ecae1', '#3182bd', '#fdae6b', '#e6550d', '#c51b7d', '#7a0177', '#31a354',
                     '#636363', '#bcbd22'],
            'nose': ['#d9d9d9', '#fdd0a2', '#fd8d3c', '#d94801', '#7f2704', '#31a354', '#636363', '#bcbd22', '#3182bd',
                     '#c51b7d'],
            'joint': ['#b2182b', '#ef8a62', '#fddbc7', '#bdbdbd', '#878787', '#d1e5f0', '#67a9cf', '#2166ac',
                      '#762a83', '#1b7837']}


def state_colors(model: str, names: list) -> list:
    """Colours by meaning for the locomotion / joint states (reverse = reds, pause = greys, forward = blues, darker
    = faster / later in the list); the model's palette for head / nose (grey = quiet, darker = more bending)."""
    if model in ('head', 'nose'):
        return PALETTES[model][:len(names)]
    fam = {'reverse': ['#b2182b', '#ef8a62', '#67001f'], 'pause': ['#bdbdbd', '#737373', '#525252'],
           'forward': ['#92c5de', '#4393c3', '#2166ac', '#053061']}
    used = {k: 0 for k in fam}
    out = []
    for i, n in enumerate(names):
        key = next((k for k in fam if k in n.split(' · ')[0]), None)
        if key is None or used[key] >= len(fam[key]):
            out.append(PALETTES['joint'][i % 10])
        else:
            out.append(fam[key][used[key]])
            used[key] += 1
    return out


def cdir(sub: str = '') -> str:
    from ..common.paths import cache_dir
    p = os.path.join(cache_dir('states'), sub)
    os.makedirs(p, exist_ok=True)
    return p


def fit_path(model: str, k: int) -> str:
    return os.path.join(cdir('fits'), f'{model}_k{k}.npz')


def model_path(model: str) -> str:
    return os.path.join(cdir(), f'model_{model}.npz')


def worm_path(name: str) -> str:
    return os.path.join(cdir(), f'{name}.npz')


# ----------------------------------------------------------------------------- the HMM (hmmlearn)
def _hmm(k: int, mc, seed: int, n_iter: int | None = None):
    from hmmlearn.hmm import GaussianHMM
    prior = 1.0 + mc.sticky * np.eye(k)
    return GaussianHMM(n_components=k, covariance_type='full', n_iter=n_iter or mc.n_iter, tol=1e-3,
                       random_state=seed, transmat_prior=prior, min_covar=1e-3, init_params='stmc', params='stmc')


def stack(mats: dict, fc, fs: float = 20.0, step: int = 1) -> tuple:
    """Concatenate the usable sequences of several worms. ``mats`` {worm: (N, D)}. Returns (X, lengths, index)
    with index = [(worm, a, b)] (frame slices before subsampling)."""
    X, lengths, index = [], [], []
    for w, Z in mats.items():
        ok = np.isfinite(Z).all(1)
        seqs = FT.sequences(ok, fs, fc.max_gap_s, fc.min_run_s)
        Zf = FT.fill(Z, seqs)
        for a, b in seqs:
            seg = Zf[a:b:step]
            if len(seg) >= 5:
                X.append(seg)
                lengths.append(len(seg))
                index.append((w, a, b))
    if not X:
        return np.zeros((0, next(iter(mats.values())).shape[1])), [], []
    return np.vstack(X), lengths, index


def fit_hmm(X: np.ndarray, lengths: list, k: int, mc, seed: int = 0):
    """One EM fit; None when it degenerates (a state collapsing onto identical values, which happens with many
    states on the few, often-zero head / nose features)."""
    h = _hmm(k, mc, seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            h.fit(X, lengths)
            h.score(X[:50])
        except ValueError:
            return None
    return h


def params(h) -> dict:
    return dict(startprob=h.startprob_, transmat=h.transmat_, means=h.means_, covars=h.covars_)


def from_params(p: dict):
    from hmmlearn.hmm import GaussianHMM
    k = len(p['means'])
    h = GaussianHMM(n_components=k, covariance_type='full', init_params='', params='')
    h.startprob_, h.transmat_, h.means_ = np.asarray(p['startprob']), np.asarray(p['transmat']), np.asarray(p['means'])
    h.covars_ = np.asarray(p['covars'])
    return h


def score(h, X: np.ndarray, lengths: list) -> float:
    """Log-likelihood per frame."""
    return float(h.score(X, lengths) / max(1, len(X)))


def ari(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def worm_folds(worms: list, n_folds: int, seed: int = 0) -> list:
    """Lists of held-out worms: every worm held out once, groups interleaved so each fold mixes sensor and GFP."""
    rng = np.random.default_rng(seed)
    w = list(worms)
    rng.shuffle(w)
    return [w[i::n_folds] for i in range(min(n_folds, len(w)))]


def fit_k(model: str, k: int, cfg, feats: FT.Features | None = None, out: str | None = None) -> str:
    """Slurm task: cross-validated + full fit of ``model`` with ``k`` states -> fits/<model>_k<k>.npz."""
    from sklearn.mixture import GaussianMixture
    mc, fc = cfg.model, cfg.feat
    F = feats or FT.Features()
    mats = {w: F.matrix(w, model, fc.signed) for w in F.worms}
    cols = F.columns(model, fc.signed)
    held = []
    for fold in worm_folds(F.worms, mc.n_folds):
        Xtr, ltr, _ = stack({w: m for w, m in mats.items() if w not in fold}, fc, step=mc.step)
        Xte, lte, _ = stack({w: mats[w] for w in fold}, fc, step=mc.step)
        if not len(Xte) or not len(Xtr):
            continue
        cand = [c for c in (fit_hmm(Xtr, ltr, k, mc, seed=s) for s in range(mc.n_init_cv)) if c is not None]
        if not cand:
            continue
        h = cand[int(np.argmax([score(c, Xtr, ltr) for c in cand]))]
        held.append((score(h, Xte, lte), score(h, Xtr, ltr), len(Xte)))
        print(f'[states] {model} K={k}: held out {fold}: {held[-1][0]:.3f} per frame (train {held[-1][1]:.3f})',
              flush=True)
    X, lengths, _ = stack(mats, fc, step=mc.step)
    fits = [f for f in (fit_hmm(X, lengths, k, mc, seed=s) for s in range(mc.n_init)) if f is not None]
    if not fits:
        print(f'[states] {model} K={k}: every fit degenerated (too many states for these features); no file written')
        return ''
    ll = [score(h, X, lengths) for h in fits]
    ib = int(np.argmax(ll))
    best = fits[ib]
    lab = [h.predict(X, lengths) for h in fits]
    seed_ari = [ari(lab[ib], l) for i, l in enumerate(lab) if i != ib]
    g = GaussianMixture(k, covariance_type='full', n_init=2, random_state=0, reg_covar=1e-3).fit(X)
    held = np.array(held) if held else np.zeros((0, 3))
    out = out or fit_path(model, k)
    np.savez(out, model=model, k=k, cols=np.array(cols), held=held, ll_full=np.array(ll), seed_ari=np.array(seed_ari),
             n_frames=len(X), signed=fc.signed, gmm_weights=g.weights_, gmm_means=g.means_, gmm_covars=g.covariances_,
             gmm_ll=float(g.score(X)), gmm_ari=ari(best.predict(X, lengths), g.predict(X)), **params(best))
    print(f'[states] {model} K={k}: {len(X)} frames x {X.shape[1]} features; full-fit log-lik/frame '
          f'{max(ll):.3f}; seed agreement (ARI) {np.round(seed_ari, 2)}; -> {out}')
    return out


# ----------------------------------------------------------------------------- choosing K
def k_curve(model: str) -> pd.DataFrame:
    """One row per fitted K: held-out log-likelihood per frame (frame-weighted mean and SEM over folds), full-fit
    log-likelihood, seed agreement, agreement with the GMM."""
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(cdir('fits'), f'{model}_k*.npz'))):
        z = np.load(f)
        held = z['held']
        if len(held):
            w = held[:, 2] / held[:, 2].sum()
            m = float((held[:, 0] * w).sum())
            se = float(np.std(held[:, 0]) / np.sqrt(len(held)))
        else:
            m = se = np.nan
        rows.append(dict(model=model, k=int(z['k']), heldout=m, heldout_sem=se, train=float(np.max(z['ll_full'])),
                         seed_ari=float(np.mean(z['seed_ari'])) if len(z['seed_ari']) else np.nan,
                         gmm_ari=float(z['gmm_ari']), gmm_ll=float(z['gmm_ll']), n_frames=int(z['n_frames'])))
    return pd.DataFrame(rows).sort_values('k').reset_index(drop=True) if rows else pd.DataFrame()


def choose_k(curve: pd.DataFrame, mc, fixed: int | None = None, k_max: int | None = None) -> int:
    """model.k_<model> when set; else the smallest K after which one more state adds < gain_min of the total
    held-out gain, never above k_max_auto."""
    if fixed is not None:
        return int(fixed)
    c = curve[np.isfinite(curve.heldout)].sort_values('k')
    ks, ll = c.k.to_numpy(int), c.heldout.to_numpy(float)
    if len(ks) < 2:
        return int(ks[0])
    total = ll.max() - ll[0]
    pick = ks[-1]
    for i in range(len(ks) - 1):
        gain = (ll[i + 1] - ll[i]) / (ks[i + 1] - ks[i])
        if total <= 0 or gain < mc.gain_min * total:
            pick = ks[i]
            break
    k_max = k_max or mc.k_max_auto
    pick = int(min(pick, max(k for k in ks if k <= k_max)))
    if 'seed_ari' in c:                                           # step down to a reproducible K
        stable = c[(c.k <= pick) & ((c.seed_ari >= mc.min_seed_ari) | c.seed_ari.isna())]
        if len(stable):
            pick = int(stable.k.max())
    return pick


# ----------------------------------------------------------------------------- order, names
def _zcol(cols: list, means: np.ndarray, name: str) -> np.ndarray:
    return means[:, cols.index(name)] if name in cols else np.zeros(len(means))


BLOCK_KEYS = {'head': ('head_amp', 'head_freq', 'd_head'), 'nose': ('nose_amp', 'nose_freq', 'd_nose')}
RANK_TAGS = {2: ['quiet', 'bending'], 3: ['quiet', 'moderate bending', 'strong bending'],
             4: ['quiet', 'weak bending', 'moderate bending', 'strong bending']}


def order_states(model: str, cols: list, means: np.ndarray) -> np.ndarray:
    """New order of the states: loco / joint by mean velocity (reverse first); head / nose by bending (amplitude +
    frequency + bending speed, quietest first)."""
    if model in BLOCK_KEYS:
        key = sum(_zcol(cols, means, c) for c in BLOCK_KEYS[model])
    else:
        key = _zcol(cols, means, 'vel')
    return np.argsort(key, kind='stable')


def name_states(model: str, cols: list, means: np.ndarray) -> list:
    """Suggested names from the state means (standardised units: 0 = this worm's median, 1 = one robust SD;
    velocity: 0 = not travelling). Rules, in plain words:
        head / nose models   ranked by bending (amplitude + frequency + speed): 'quiet' ... 'strong bending'
        loco / joint         'reverse' = mean velocity below -0.3; 'pause' = speed clearly below the worm's median
                             (< -0.3) and not reversing; otherwise 'forward'. Several forward (or reverse) states
                             are ranked by speed: slow / (medium) / fast.
        joint                + 'head/nose quiet' or 'head/nose active' from the mean head + nose bending speed."""
    g = lambda n: _zcol(cols, means, n)                           # noqa: E731
    k = len(means)
    if model in BLOCK_KEYS:
        tags = RANK_TAGS.get(k, [f'bending level {i + 1}' for i in range(k)])
        key = sum(g(c) for c in BLOCK_KEYS[model])
        rank = np.argsort(np.argsort(key))
        return [f'{model} {tags[r]}' for r in rank]
    base = ['reverse' if g('vel')[i] < -0.3 else 'pause' if g('speed')[i] < -0.3 else 'forward' for i in range(k)]
    out = list(base)
    for nm in ('reverse', 'forward', 'pause'):
        ix = [i for i, n in enumerate(base) if n == nm]
        if len(ix) > 1:
            rank = np.argsort(np.argsort(g('speed')[ix]))
            tags = {2: ['slow', 'fast'], 3: ['slow', 'medium', 'fast']}.get(len(ix), [f'speed {j + 1}' for j in range(len(ix))])
            if nm == 'pause':
                rank = np.argsort(np.argsort(g('v_post')[ix]))
                tags = {2: ['still', 'bending']}.get(len(ix), [f'{j + 1}' for j in range(len(ix))])
            for i, r in zip(ix, rank):
                out[i] = f'{nm}, {tags[r]}' if nm == 'pause' else f'{tags[r]} {nm}'
    if model == 'joint':
        act = (g('d_head') + g('d_nose')) / 2
        out = [f'{n} · head/nose {"active" if act[i] >= 0 else "quiet"}' for i, n in enumerate(out)]
        for nm in set(out):
            ix = [i for i, n in enumerate(out) if n == nm]
            if len(ix) > 1:
                for j, i in enumerate(ix):
                    out[i] = f'{nm} ({j + 1})'
    return out


def select(cfg, models=None) -> dict:
    """Choose K per model from the fits, order and name the states -> model_<model>.npz. Returns {model: K}."""
    mc = cfg.model
    out = {}
    for m in (models or mc.models):
        curve = k_curve(m)
        if curve.empty:
            print(f'[states] {m}: no fits (g5ht-analysis slurm states --stage fit)')
            continue
        k = choose_k(curve, mc, getattr(mc, f'k_{m}'), mc.k_max_block if m in BLOCK_KEYS else None)
        if not os.path.exists(fit_path(m, k)):
            raise FileNotFoundError(f'{fit_path(m, k)} missing: g5ht-analysis slurm states --stage fit -- --model {m} --k {k}')
        z = np.load(fit_path(m, k))
        cols = [str(c) for c in z['cols']]
        o = order_states(m, cols, z['means'])
        means, covars = z['means'][o], z['covars'][o]
        from scipy.optimize import linear_sum_assignment
        cost = ((means[:, None, :] - z['gmm_means'][None]) ** 2).sum(-1)          # match GMM components to states
        _, go = linear_sum_assignment(cost)
        np.savez(model_path(m), model=m, k=k, cols=np.array(cols), startprob=z['startprob'][o],
                 transmat=z['transmat'][np.ix_(o, o)], means=means, covars=covars,
                 names=np.array(name_states(m, cols, means)), signed=bool(z['signed']),
                 gmm_weights=z['gmm_weights'][go], gmm_means=z['gmm_means'][go], gmm_covars=z['gmm_covars'][go],
                 curve=curve.to_json(), auto=getattr(mc, f'k_{m}') is None)
        out[m] = k
        print(f'[states] {m}: K = {k} ({"automatic" if getattr(mc, f"k_{m}") is None else "fixed"}); '
              f'states: {name_states(m, cols, means)}')
    return out


class Model:
    """A chosen model (model_<name>.npz)."""

    def __init__(self, model: str, f: str | None = None):
        f = f or model_path(model)
        if not os.path.exists(f):
            raise FileNotFoundError(f'{f} missing: g5ht-analysis slurm states --chain')
        z = np.load(f)
        self.name, self.k = model, int(z['k'])
        self.cols = [str(c) for c in z['cols']]
        self.names = [str(n) for n in z['names']]
        self.p = {k: z[k] for k in ('startprob', 'transmat', 'means', 'covars')}
        self.gmm = {k: z[f'gmm_{k}'] for k in ('weights', 'means', 'covars')}
        self.signed = bool(z['signed'])
        self.curve = pd.read_json(io.StringIO(str(z['curve']))) if 'curve' in z.files else pd.DataFrame()
        self.auto = bool(z['auto']) if 'auto' in z.files else True
        self.colors = state_colors(model, self.names)
        self.hmm = from_params(self.p)

    def dwell_s(self, fs: float = 20.0, step: int = 2) -> np.ndarray:
        """Expected dwell time of each state from its self-transition probability (fitted at fs / step Hz)."""
        return 1.0 / np.clip(1 - np.diag(self.p['transmat']), 1e-9, None) * step / fs

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(dict(state=np.arange(self.k), name=self.names, expected_dwell_s=self.dwell_s(),
                                 color=self.colors)).set_index('state')

    def gmm_predict(self, X: np.ndarray) -> np.ndarray:
        from scipy.stats import multivariate_normal
        lp = np.stack([np.log(self.gmm['weights'][j]) + multivariate_normal(self.gmm['means'][j], self.gmm['covars'][j],
                                                                           allow_singular=True).logpdf(X)
                       for j in range(self.k)], 1)
        return lp.reshape(len(X), self.k).argmax(1)


# ----------------------------------------------------------------------------- decoding
def decode_matrix(M: Model, Z: np.ndarray, fc, fs: float = 20.0, step: int = 2) -> dict:
    """Viterbi states, posteriors and GMM labels of one worm's (N, D) matrix at 20 Hz. The model was fitted on every
    ``step``-th frame, so its switching probabilities are per step; each of the ``step`` interleaved subsequences
    is decoded with them and the results interleaved back (equivalent time scale, full 20 Hz output)."""
    N = len(Z)
    state = np.full(N, -1, int)
    gmm = np.full(N, -1, int)
    post = np.full((N, M.k), np.nan)
    seqs = FT.sequences(np.isfinite(Z).all(1), fs, fc.max_gap_s, fc.min_run_s)
    Zf = FT.fill(Z, seqs)
    for a, b in seqs:
        for o in range(step):
            seg = Zf[a + o:b:step]
            if len(seg) < 2:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                state[a + o:b:step] = M.hmm.predict(seg)
                post[a + o:b:step] = M.hmm.predict_proba(seg)
        gmm[a:b] = M.gmm_predict(Zf[a:b])
    return dict(state=state, post=post, gmm=gmm)


def decode(name: str, cfg, feats: FT.Features | None = None, models=None, out: str | None = None) -> str:
    """Classify every frame of one worm with each chosen model -> cache/states/<worm>.npz."""
    F = feats or FT.Features()
    store = dict(t=F.t(name), name=name)
    for m in (models or cfg.model.models):
        if not os.path.exists(model_path(m)):
            continue
        M = Model(m)
        r = decode_matrix(M, F.matrix(name, m, M.signed), cfg.feat, step=cfg.model.step)
        store[f'{m}_state'], store[f'{m}_post'], store[f'{m}_gmm'] = r['state'], r['post'].astype(np.float32), r['gmm']
        occ = np.bincount(r['state'][r['state'] >= 0], minlength=M.k) / max(1, (r['state'] >= 0).sum())
        print(f'[states] {name} {m}: {np.mean(r["state"] >= 0):.0%} of frames classified; occupancy '
              f'{np.round(occ, 2)}')
    out = out or worm_path(name)
    np.savez_compressed(out, **store)
    return out


def load_states(name: str) -> dict:
    f = worm_path(name)
    if not os.path.exists(f):
        raise FileNotFoundError(f'{f} missing: g5ht-analysis slurm states --chain (or --stage decode)')
    z = np.load(f)
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------- bouts, volumes
def bouts(state: np.ndarray, t: np.ndarray, fs: float = 20.0, min_s: float = 0.0, merge_gap_s: float = 0.0
          ) -> pd.DataFrame:
    """Every run of one state: state, i0, i1 (frame slice), t0, t1, dur_s, prev (state before; -1 = unclassified)."""
    rows = []
    s = np.asarray(state, int)
    cuts = np.flatnonzero(np.diff(s)) + 1
    a = 0
    for b in list(cuts) + [len(s)]:
        if s[a] >= 0 and (b - a) / fs >= min_s:
            rows.append(dict(state=int(s[a]), i0=a, i1=b, t0=t[a], t1=t[b - 1], dur_s=(b - a) / fs,
                             prev=int(s[a - 1]) if a > 0 else -1))
        a = b
    return pd.DataFrame(rows, columns=['state', 'i0', 'i1', 't0', 't1', 'dur_s', 'prev'])


def onsets(state: np.ndarray, t: np.ndarray, k: int, mc, fs: float = 20.0) -> np.ndarray:
    """Onset times (s) of state k: bouts >= min_bout_s that were not in k for min_pre_s before."""
    s = np.asarray(state, int)
    pre = int(round(mc.min_pre_s * fs))
    out = []
    for b in bouts(s, t, fs, mc.min_bout_s).query('state == @k').itertuples():
        if b.i0 >= pre and (s[b.i0 - pre:b.i0] != k).all() and (s[b.i0 - pre:b.i0] >= 0).all():
            out.append(t[b.i0])
    return np.asarray(out, float)


def transitions(state: np.ndarray, k: int) -> np.ndarray:
    """(K, K) counts of switches from row state to column state (self-transitions and unclassified frames left out)."""
    s = np.asarray(state, int)
    a, b = s[:-1], s[1:]
    m = (a >= 0) & (b >= 0) & (a != b)
    C = np.zeros((k, k))
    np.add.at(C, (a[m], b[m]), 1)
    return C


def to_volumes(post: np.ndarray, state: np.ndarray, vol: np.ndarray, T: int, min_frac: float = 0.5) -> tuple:
    """Per confocal volume: occupancy (T, K) = fraction of the volume's classified frames in each state (posterior
    mean), and the majority state (T,) (-1 = too few classified frames)."""
    ok = state >= 0
    occ, frac = P.to_volumes(np.where(ok[:, None], post, np.nan), vol, T, ok, 'mean', min_frac)
    maj = np.where(np.isfinite(occ).all(1), np.nan_to_num(occ, nan=-1).argmax(1), -1)
    return occ, maj
