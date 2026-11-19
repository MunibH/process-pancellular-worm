"""The 20 Hz features the behaviour classifiers see.

Plain words
    Every NIR frame is described by a short list of numbers, in five blocks:

    travel   vel, speed                   signed velocity and speed of the worm on the plate (µm/s): forward /
                                          reverse / not travelling
    posture  wave_amp                     size of the body wave: sqrt(alpha_1^2 + alpha_2^2) (rad)
             wave_rot                     alpha_1 d alpha_2/dt - alpha_2 d alpha_1/dt (rad^2/s): how fast, and in
                                          which direction, the wave travels along the body (its sign flips between
                                          forward and reverse crawling; it does not depend on which side is up)
             a3_abs, a4_abs               |alpha_3|, |alpha_4|: the less common shapes (deep bends, head-only)
             v_post, body_vpost           posture velocity (rad/s): whole analysed stretch / behind the head
             b_body_abs                   |body angle| (deg): how folded the anterior body is
    curv     curv_<µm>                    |curvature| in 50 µm bins behind the head (rad/mm), then pooled PCs
             curv_rate                    |d|kappa|/dt| (rad/mm/s)
    head     b_head_abs, d_head, head_freq, head_amp     (independent of feat.arc_um: usable in every frame with
    nose     b_nose_abs, d_nose, nose_freq, nose_amp      a centreline, however little of the body is in view)
             (+ nose_rel_speed with feat.use_dlc)
    signed   a1..a4, da1..da4, kap_<µm>   the raw eigenworm amplitudes, their derivatives and signed curvature.
                                          Only used with feat.signed=True: their sign depends on which side the
                                          worm lies on and on the phase of the body wave, so states then split
                                          into "bent left" / "bent right" versions of one behaviour.

    Each feature is smoothed (feat.smooth_s; magnitudes over feat.env_s), then put on a common scale.
    Travel, posture and curvature PER WORM (worms differ in size, speed and how much of the body is in view):
    non-negative features are square-rooted (their distributions are skewed) and divided by their robust SD after
    removing the median; signed features are divided by their robust SD without removing anything (0 stays 0, so
    forward / reverse keep their meaning). Head and nose features THE SAME IN EVERY WORM (square root, then the
    pooled mean and SD): degrees and Hz mean the same in every worm, and frequency / amplitude are 0 much of the
    time, so a per-worm median would make "quiet" mean different things in different worms (it did: the states
    split by worm). Values are clipped at +- feat.clip.

    Frames lacking any feature are left out; gaps <= feat.max_gap_s are bridged, longer ones start a new sequence.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ..kinematics import posture as P
from ..kinematics.posture import runs

UM = 1000.0
MODEL_BLOCKS = {'loco': ('travel', 'posture', 'curv'), 'head': ('head',), 'nose': ('nose',),
                'joint': ('travel', 'posture', 'curv', 'head', 'nose')}
SIGNED0 = ('vel', 'wave_rot')                         # signed, scaled without centring
UNITS = {'vel': 'µm/s', 'speed': 'µm/s', 'wave_amp': 'rad', 'wave_rot': 'rad²/s', 'a3_abs': 'rad', 'a4_abs': 'rad',
         'v_post': 'rad/s', 'body_vpost': 'rad/s', 'b_body_abs': 'deg', 'curv_rate': 'rad/mm/s',
         'b_head_abs': 'deg', 'd_head': 'deg/s', 'head_freq': 'Hz', 'head_amp': 'deg',
         'b_nose_abs': 'deg', 'd_nose': 'deg/s', 'nose_freq': 'Hz', 'nose_amp': 'deg', 'nose_rel_speed': 'µm/s'}
# the raw measures shown when describing a state (in this order)
PROFILE = ('vel', 'speed', 'wave_amp', 'wave_rot', 'v_post', 'b_body_abs', 'b_head_abs', 'd_head', 'head_freq',
           'head_amp', 'b_nose_abs', 'd_nose', 'nose_freq', 'nose_amp')


def path() -> str:
    from ..common.paths import cache_dir
    return os.path.join(cache_dir('states'), 'features.npz')


def _ma(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return np.asarray(x, float)
    return pd.DataFrame(x).rolling(n, center=True, min_periods=max(1, n // 2)).mean().to_numpy(float).reshape(np.shape(x)).copy()


def _bins(s_um: np.ndarray, lo: float, hi: float, width: float) -> list:
    edges = np.arange(lo, hi + 1e-6, width)
    if len(edges) < 2:
        edges = np.array([lo, hi])
    edges[-1] = hi
    return [(a, b, np.flatnonzero((s_um >= a) & (s_um < b))) for a, b in zip(edges[:-1], edges[1:])]


def raw(kin, B: dict, cfg) -> tuple:
    """(DataFrame (N, F) of smoothed raw features, {block: [columns]}) for one worm. ``kin`` must have been computed
    with ``cfg.feat_cfg()`` (the feat.arc_um stretch); ``B`` = ``bends.compute``."""
    fc, fs = cfg.feat, kin.fs
    n_s, n_e = max(1, int(round(fc.smooth_s * fs))), max(1, int(round(fc.env_s * fs)))
    sm = lambda x: _ma(np.asarray(x, float), n_s)                    # noqa: E731
    env = lambda x: _ma(np.abs(np.asarray(x, float)), n_e)           # noqa: E731
    lv = kin.loco_valid
    a, da = kin.alpha[:, :fc.n_modes], kin.dalpha[:, :fc.n_modes]
    F, blocks = {}, {k: [] for k in ('travel', 'posture', 'curv', 'head', 'nose', 'signed')}

    def put(block, name, x):
        F[name] = x
        blocks[block].append(name)

    put('travel', 'vel', sm(np.where(lv, kin.velocity, np.nan) * UM))
    put('travel', 'speed', sm(np.where(lv, kin.speed, np.nan) * UM))
    put('posture', 'wave_amp', sm(np.hypot(a[:, 0], a[:, 1])))
    put('posture', 'wave_rot', sm(a[:, 0] * da[:, 1] - a[:, 1] * da[:, 0]))
    for i in range(2, fc.n_modes):
        put('posture', f'a{i + 1}_abs', env(a[:, i]))
    put('posture', 'v_post', sm(kin.v_post))
    put('posture', 'body_vpost', sm(kin.feats['body_vpost']))
    put('posture', 'b_body_abs', env(B['b_body']))
    s_mid = (kin.s_um[:-1] + kin.s_um[1:]) / 2                        # kappa lives between the angle samples
    h = cfg.kin.head_um[1]
    for a0, a1, ix in _bins(s_mid, h, fc.arc_um, fc.curv_bin_um):
        if ix.size:
            put('curv', f'curv_{a0:.0f}', env(np.nanmean(np.abs(kin.kappa[:, ix]), axis=1)))
            put('signed', f'kap_{a0:.0f}', sm(np.nanmean(kin.kappa[:, ix], axis=1)))
    put('curv', 'curv_rate', sm(kin.feats['curv_rate']))
    put('head', 'b_head_abs', env(B['b_head']))
    put('head', 'd_head', sm(B['d_head']))
    put('head', 'head_freq', B['head_freq'])
    put('head', 'head_amp', sm(B['head_amp']))
    put('nose', 'b_nose_abs', env(B['b_nose']))
    put('nose', 'd_nose', sm(B['d_nose']))
    put('nose', 'nose_freq', B['nose_freq'])
    put('nose', 'nose_amp', sm(B['nose_amp']))
    if fc.use_dlc:
        put('nose', 'nose_rel_speed', sm(kin.feats['nose_rel_speed']))
    for i in range(fc.n_modes):
        put('signed', f'a{i + 1}', sm(a[:, i]))
    for i in range(fc.n_modes):
        put('signed', f'da{i + 1}', sm(da[:, i]))
    X = pd.DataFrame(F)
    base = np.asarray(kin.valid_nir, bool)                        # a centreline exists (any length)
    for b, cs in blocks.items():                                 # smoothing must not leak into invalid frames; only
        bad = ~base if b in ('travel', 'head', 'nose') else ~kin.valid   # posture / curvature need the full stretch
        X.loc[bad, cs] = np.nan
    return X, blocks


def _rsd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 10:
        return 1.0
    s = 1.4826 * np.median(np.abs(x - np.median(x)))
    if not s > 0:
        s = np.std(x)
    return float(s) if s > 0 else 1.0


def is_signed(c: str) -> bool:
    return c in SIGNED0 or (c[0] == 'a' and c[1:].isdigit()) or c.startswith(('da', 'kap_'))


def pooled_scale(Xs: list, cols: list) -> dict:
    """{column: (mean, SD)} of sqrt(x) over the frames of every worm, for the columns scaled the same in all worms."""
    out = {}
    for c in cols:
        r = np.concatenate([np.sqrt(np.clip(X[c].to_numpy(float), 0, None)) for X in Xs])
        r = r[np.isfinite(r)]
        out[c] = (float(r.mean()), float(r.std()) or 1.0)
    return out


def standardise(X: pd.DataFrame, clip: float = 6.0, pooled: dict | None = None) -> tuple:
    """Scaling (module docstring). Columns in ``pooled`` {column: (centre, scale)} use those values (the same in
    every worm); the others this worm's median / robust SD. Returns (Z DataFrame, {column: (kind, centre, scale)})."""
    Z, info = {}, {}
    for c in X.columns:
        x = X[c].to_numpy(float)
        if is_signed(c):
            kind, cen, sc = 'signed', 0.0, _rsd(x)
            z = x / sc
        else:
            r = np.sqrt(np.clip(x, 0, None))
            if pooled and c in pooled:
                kind, (cen, sc) = 'sqrt, pooled', pooled[c]
            else:
                kind, cen, sc = 'sqrt', float(np.nanmedian(r)) if np.isfinite(r).any() else 0.0, _rsd(r)
            z = (r - cen) / sc
        Z[c] = np.clip(z, -clip, clip)
        info[c] = (kind, cen, sc)
    return pd.DataFrame(Z), info


def sequences(ok: np.ndarray, fs: float, max_gap_s: float, min_run_s: float) -> list:
    """[(a, b)] frame slices to classify: runs of usable frames after bridging gaps <= max_gap_s, >= min_run_s long."""
    use = np.asarray(ok, bool).copy()
    g = int(round(max_gap_s * fs))
    for a, b in runs(~use):
        if b - a <= g and a > 0 and b < len(use):
            use[a:b] = True
    m = int(round(min_run_s * fs))
    return [(a, b) for a, b in runs(use) if b - a >= m]


def fill(Z: np.ndarray, seqs: list) -> np.ndarray:
    """Z with the bridged gaps inside each sequence linearly interpolated (columns independently)."""
    Z = np.array(Z, float)
    for a, b in seqs:
        seg = Z[a:b]
        bad = ~np.isfinite(seg).all(1)
        if bad.any():
            i = np.arange(b - a)
            for j in range(seg.shape[1]):
                seg[bad, j] = np.interp(i[bad], i[~bad], seg[~bad, j])
    return Z


# ----------------------------------------------------------------------------- every worm (Slurm stage `features`)
def worm(name: str, cfg, pooled: dict | None = None) -> dict:
    """Raw + standardised features, bending measures and the valid mask of one worm."""
    from ..kinematics.data import load_kin
    from . import bends
    kin = load_kin(name).compute(cfg.feat_cfg())
    B = bends.compute(kin, cfg)
    X, blocks = raw(kin, B, cfg)
    Z, info = standardise(X, cfg.feat.clip, pooled)
    return dict(name=name, kin=kin, bends=B, X=X, Z=Z, blocks=blocks, scale=info)


def build(names: list, cfg, out: str | None = None) -> str:
    """Features of every worm with a kinematics cache -> cache/states/features.npz:
    raw/<worm> (N, F), z/<worm> (N, F), t/<worm> (N,), cols, blocks (json), fs; pooled (json: the head / nose
    scaling); the pooled curvature PCA (curv_cols, curv_mean, curv_comps, curv_evr: the PCs reaching feat.pca_var
    replace the curvature bins)."""
    from ..kinematics.data import kin_path
    out = out or path()
    W = {}
    for n in names:
        if not os.path.exists(kin_path(n)):
            print(f'[states] {n}: no kinematics cache, skipped')
            continue
        try:
            W[n] = worm(n, cfg)
        except Exception as e:                                       # noqa: BLE001
            print(f'[states] {n}: skipped ({type(e).__name__}: {e})')
    if not W:
        raise FileNotFoundError('no kinematics caches: g5ht-analysis slurm kinematics --chain')
    first = next(iter(W.values()))
    cols, blocks = list(first['X'].columns), first['blocks']
    pooled = pooled_scale([w['X'] for w in W.values()], blocks['head'] + blocks['nose'])
    store, curv = {}, []
    cc = [c for c in blocks['curv'] if c != 'curv_rate']
    for n, w in W.items():
        Z, _ = standardise(w['X'], cfg.feat.clip, pooled)
        store[f'raw/{n}'] = w['X'].to_numpy(np.float32)
        store[f'z/{n}'] = Z.to_numpy(np.float32)
        store[f't/{n}'] = w['kin'].t
        zc = Z[cc].to_numpy(float)
        curv.append(zc[np.isfinite(zc).all(1)])
        fr = {m: np.isfinite(Z[[c for b in MODEL_BLOCKS[m] for c in blocks[b]]].to_numpy()).all(1).mean()
              for m in MODEL_BLOCKS}
        print(f'[states] {n}: {len(Z)} frames; usable loco {fr["loco"]:.0%}, head {fr["head"]:.0%}, joint '
              f'{fr["joint"]:.0%}; '
              f'{len(w["bends"]["events"]["nose"])} nose / {len(w["bends"]["events"]["head"])} head bending events')
    C = np.vstack(curv)
    mu = C.mean(0)
    _, sv, Vt = np.linalg.svd(C - mu, full_matrices=False)
    evr = sv ** 2 / (sv ** 2).sum()
    k = int(np.searchsorted(np.cumsum(evr), cfg.feat.pca_var) + 1)
    np.savez_compressed(out, worms=np.array(list(W)), cols=np.array(cols), blocks=json.dumps(blocks),
                        fs=20.0, curv_cols=np.array(cc), curv_mean=mu, curv_comps=Vt[:k], curv_evr=evr,
                        pooled=json.dumps(pooled),
                        feat=json.dumps({k_: v for k_, v in cfg.feat.__dict__.items()}), **store)
    print(f'[states] {len(W)} worms -> {out}; curvature: {len(cc)} bins -> {k} PCs '
          f'({np.cumsum(evr)[k - 1]:.0%} of the variance)')
    return out


class Features:
    """cache/states/features.npz, with the model matrices assembled on demand."""

    def __init__(self, f: str | None = None):
        f = f or path()
        if not os.path.exists(f):
            raise FileNotFoundError(f'{f} missing: g5ht-analysis slurm states --chain (or --stage features)')
        z = np.load(f, allow_pickle=False)
        self.z = z
        self.worms = [str(w) for w in z['worms']]
        self.cols = [str(c) for c in z['cols']]
        self.blocks = json.loads(str(z['blocks']))
        self.curv_cols = [str(c) for c in z['curv_cols']]
        self.curv_mean, self.curv_comps, self.curv_evr = z['curv_mean'], z['curv_comps'], z['curv_evr']
        self.feat = json.loads(str(z['feat']))
        self.pooled = {k: tuple(v) for k, v in json.loads(str(z['pooled'])).items()} if 'pooled' in z.files else {}

    def raw(self, name: str) -> pd.DataFrame:
        return pd.DataFrame(self.z[f'raw/{name}'].astype(float), columns=self.cols)

    def t(self, name: str) -> np.ndarray:
        return self.z[f't/{name}']

    def columns(self, model: str, signed: bool = False) -> list:
        """Column names of a model's matrix (curvature bins replaced by curv_pc<i>)."""
        out = []
        for b in MODEL_BLOCKS[model]:
            for c in self.blocks[b]:
                if c in self.curv_cols:
                    continue
                out.append(c)
            if b == 'curv':
                out += [f'curv_pc{i + 1}' for i in range(len(self.curv_comps))]
        if signed and model not in ('head', 'nose'):
            out += self.blocks['signed']
        return out

    def matrix(self, name: str, model: str, signed: bool = False) -> np.ndarray:
        """(N, D) standardised matrix of one worm for ``model`` (NaN rows = not usable)."""
        Z = pd.DataFrame(self.z[f'z/{name}'].astype(float), columns=self.cols)
        pcs = (Z[self.curv_cols].to_numpy(float) - self.curv_mean) @ self.curv_comps.T
        s1 = np.nanstd(pcs[:, 0])                                     # PC1 to unit SD; the others keep their relative size
        for i in range(pcs.shape[1]):
            Z[f'curv_pc{i + 1}'] = pcs[:, i] / s1 if s1 > 0 else pcs[:, i]
        return Z[self.columns(model, signed)].to_numpy(float).copy()
