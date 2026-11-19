"""One eigenworm basis for every worm.

Fitted on the angles of the analysed stretch (``KinCfg.arc_um`` µm from the nose, edge-clear frames; see
``posture.resample_arc``). The NIR pipeline fits a PCA per recording (``nir_rez.h5:/pca``), so mode 1 of one worm need not be mode 1 of
another (order, sign and shape can differ). Here one PCA is fitted on angles pooled from every worm with a
kinematics cache (an equal number of valid frames per worm, so long recordings do not dominate) and saved to
``cache/kinematics/eigenworms.npz``:

    components (K, 100)   e_i(s), unit vectors, head -> tail; sign fixed so the largest |entry| is positive
    mean (100,)           pooled mean angle profile (subtracted before projecting)
    evr (K,)              fraction of the pooled angle variance per mode
    worms, n_frames       which worms / how many frames went in
    arc_um, s_um          the sampling: angles at s_um µm from the nose over the first arc_um (0 = NIR fractions)
"""
from __future__ import annotations

import os

import numpy as np

N_MODES_STORED = 8


def path(arc_um: float | None = None) -> str:
    """eigenworms.npz for the default arc (KinCfg.arc_um, notebook 16); eigenworms_arc<µm>.npz for any other
    (e.g. the 650 µm stretch of the behaviour-state features, notebook 17)."""
    from ..common.paths import cache_dir
    from .config import KinCfg
    d = cache_dir('kinematics')
    if arc_um is None or np.isclose(arc_um, KinCfg().arc_um):
        return os.path.join(d, 'eigenworms.npz')
    return os.path.join(d, f'eigenworms_arc{arc_um:g}.npz')


def fit(names: list, kc=None, n_modes: int = N_MODES_STORED, n_per_worm: int = 4000, seed: int = 0,
        out: str | None = None, cache_dir_: str | None = None) -> dict:
    """Pooled PCA of the analysed angles (``kc.arc_um`` sampling, edge-clear frames) of ``names``."""
    from .config import KinCfg
    from .data import kin_path, load_kin
    kc = kc or KinCfg()
    rng = np.random.default_rng(seed)
    X, used, nf = [], [], []
    for n in names:
        f = kin_path(n, cache_dir_)
        if not os.path.exists(f):
            print(f'[basis] {n}: no kinematics cache, skipped')
            continue
        k = load_kin(n, cache_dir_)
        k.angles_nir, k.valid_nir = k.angles, k.valid
        A, ok, s_um, _ = k.body(kc)
        idx = np.flatnonzero(ok)
        if idx.size < 100:
            print(f'[basis] {n}: only {idx.size} usable frames, skipped')
            continue
        idx = rng.choice(idx, min(n_per_worm, idx.size), replace=False)
        X.append(A[idx])
        used.append(n)
        nf.append(idx.size)
    if not X:
        raise FileNotFoundError('no kinematics caches: run `g5ht-analysis slurm kinematics --stage extract --all-worms`')
    X = np.vstack(X)
    mean = X.mean(0)
    U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = s ** 2
    comps = Vt[:n_modes]
    sign = np.sign(comps[np.arange(len(comps)), np.abs(comps).argmax(1)])
    comps = comps * sign[:, None]
    B = dict(components=comps, mean=mean, evr=var[:n_modes] / var.sum(), evr_all=var / var.sum(),
             worms=np.array(used), n_frames=np.array(nf), arc_um=float(kc.arc_um or 0.0), s_um=s_um)
    out = out or path(kc.arc_um)
    np.savez(out, **B)
    print(f'[basis] {len(used)} worms, {X.shape[0]} frames, arc_um={kc.arc_um:g} -> {out}; variance explained by modes '
          f'1-{n_modes}: ' + ', '.join(f'{v:.2f}' for v in B['evr']) + f' (cumulative {B["evr"].sum():.2f})')
    return B


def load(f: str | None = None, arc_um: float | None = None) -> dict:
    f = f or path(arc_um)
    if not os.path.exists(f):
        extra = '' if f.endswith('eigenworms.npz') else f' -- --arc-um {arc_um:g}'
        raise FileNotFoundError(f'{f} missing: run `g5ht-analysis slurm kinematics --stage basis{extra}` '
                                '(after the extract stage)')
    z = np.load(f)
    return {k: z[k] for k in z.files}


def compare(pooled: np.ndarray, own: np.ndarray) -> dict:
    """|cos| between every pooled and own mode, and the principal angles (deg) between the spanned subspaces."""
    from scipy.linalg import subspace_angles
    P = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    O = own / np.linalg.norm(own, axis=1, keepdims=True)
    k = min(len(P), len(O))
    return dict(cos=np.abs(P @ O.T), angles_deg=np.degrees(subspace_angles(P[:k].T, O[:k].T)))
