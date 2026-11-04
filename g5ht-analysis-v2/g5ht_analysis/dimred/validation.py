"""Is a component real? Reliability, dimensionality, cross-validation and artifact screens.

All cross-validation is *blocked in time* (contiguous blocks with edge gaps, see DimRedData) and,
where voxels are split, *blocked in space* (checkerboard of voxel blocks), so neither temporal
autocorrelation nor the spatial correlation of preprocessing noise can leak between halves.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment
from scipy.signal import welch
from sklearn.utils.extmath import randomized_svd

from .constants import EPOCHS, SUSPECT
from .data import DimRedData, distance_to_boundary_um
from .methods import Decomposition, _real_basis, fit_pca


# ======================================================================== matching
def match_components(A: np.ndarray, B: np.ndarray):
    """Hungarian matching of rows of A to rows of B by |corr|. Returns (perm, |r| per row of A)."""
    def z(M):
        M = np.abs(M) if np.iscomplexobj(M) else M
        M = M - M.mean(1, keepdims=True)
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    C = np.abs(z(A) @ z(B).T)
    i, j = linear_sum_assignment(-C)
    perm = np.full(A.shape[0], -1)
    r = np.zeros(A.shape[0])
    perm[i] = j
    r[i] = C[i, j]
    return perm, r


# ======================================================================== SVCA
def svca(d: DimRedData, n_comp: int = 40, epoch: Optional[str] = None, n_folds: int = 2,
         n_null: int = 10, seed: int = 0, plateau: float = 0.95, min_frac: Optional[float] = None) -> dict:
    """Shared variance component analysis (Stringer et al. 2019) with blocked splits.

    Voxels are split into checkerboard halves A/B; on training time blocks the SVD of the A-B
    cross-covariance gives paired projections; on test blocks the covariance of the projections is
    the *reliable* variance of each dimension (independent noise contributes zero on average).
    The null circularly shifts half B in time on the test set.

    Returns dict: reliable (n,), total (n,), frac (reliable/total), cum_frac_of_total
    (cumulative reliable variance / total test variance), shared_frac (its value at n_comp: the
    fraction of held-out variance shared across distant voxels), null95 (n,), n_reliable (leading
    run of dims beating the null with reliable fraction >= min_frac), n_plateau (smallest rank with
    ``plateau`` of the reliable variance, for reference), saturated (n_reliable == n_comp).
    """
    rng = np.random.default_rng(seed)
    min_frac = d.cfg.min_reliable_frac if min_frac is None else min_frac
    A_cols = d.spatial_half == 0
    B_cols = d.spatial_half == 1                     # guard voxels (-1) are in neither half
    rel, tot, null, total_var = [], [], [], []
    for fold in range(n_folds):
        tr, te = d.split_rows(fold, n_folds, epoch)
        if tr.sum() < 10 or te.sum() < 10:
            continue
        center = 'global' if epoch is None else 'rows'
        Xa = d.scaled(np.flatnonzero(tr), A_cols, center)
        Xb = d.scaled(np.flatnonzero(tr), B_cols, center)
        if epoch is None:
            w = d.row_weights(np.flatnonzero(tr))
            Xa, Xb = Xa * w[:, None], Xb * w[:, None]
        nc = int(min(n_comp, tr.sum() - 1))
        Ua, sa, Vat = np.linalg.svd(Xa.astype(np.float64), full_matrices=False)
        Ub, sb, Vbt = np.linalg.svd(Xb.astype(np.float64), full_matrices=False)
        M = (sa[:, None] * (Ua.T @ Ub)) * sb[None]
        u, s, vt = np.linalg.svd(M)
        Pa = Vat.T @ u[:, :nc]                     # (Va, nc)
        Pb = Vbt.T @ vt[:nc].T                     # (Vb, nc)
        Ta = d.scaled(np.flatnonzero(te), A_cols, center)
        Tb = d.scaled(np.flatnonzero(te), B_cols, center)
        sa_t, sb_t = Ta @ Pa, Tb @ Pb
        n = sa_t.shape[0]
        rel.append((sa_t * sb_t).sum(0) / n)
        tot.append(((sa_t ** 2).sum(0) + (sb_t ** 2).sum(0)) / (2 * n))
        total_var.append(((Ta ** 2).sum() + (Tb ** 2).sum()) / (2 * n))
        nb = []
        for _ in range(n_null):
            sh = rng.integers(n // 4, 3 * n // 4)
            nb.append((sa_t * np.roll(sb_t, sh, axis=0)).sum(0) / n)
        null.append(np.percentile(np.stack(nb), 95, axis=0))
    if not rel:
        return {'n_reliable': 0, 'n_significant': 0, 'n_plateau': 0, 'saturated': False, 'shared_frac': np.nan,
                'reliable': np.zeros(0), 'total': np.zeros(0), 'frac': np.zeros(0), 'cum_frac_of_total': np.zeros(0),
                'null95': np.zeros(0), 'plateau': plateau, 'min_frac': min_frac, 'epoch': epoch or 'joint'}
    L = min(len(x) for x in rel)
    rel = np.mean([x[:L] for x in rel], 0)
    tot = np.mean([x[:L] for x in tot], 0)
    null = np.mean([x[:L] for x in null], 0)
    total_var = float(np.mean(total_var))
    frac = rel / np.maximum(tot, 1e-12)
    # a dimension is reliable if its held-out cross-half covariance beats the null AND is at least
    # `min_frac` of its variance (signal >= noise in that projection). The rank is the leading run.
    sig = (rel > null) & (frac >= min_frac)
    n_rel = int(np.argmin(sig)) if not sig.all() else len(sig)
    # accumulate only dimensions that beat the null: clipping noise dims at 0 instead would add their
    # positive fluctuations and build a long fake tail when the test set is short (pre epoch)
    cum = np.cumsum(np.where(rel > null, rel, 0.0)) / max(total_var, 1e-12)
    n_plateau = int(np.searchsorted(cum, plateau * cum[-1]) + 1) if cum[-1] > 0 else 0
    return {'reliable': rel, 'total': tot, 'frac': frac,
            'cum_frac_of_total': cum, 'shared_frac': float(cum[-1]),
            'null95': null, 'n_reliable': n_rel, 'n_significant': n_rel, 'n_plateau': n_plateau,
            'saturated': bool(n_rel >= len(sig)), 'plateau': plateau, 'min_frac': min_frac,
            'epoch': epoch or 'joint'}


# ======================================================================== shuffle null / parallel analysis
def shuffle_null(d: DimRedData, k: int = 40, n_shuffles: int = 20, weighting: Optional[str] = None,
                 seed: int = 0, rows=None) -> dict:
    """Parallel analysis against a circular-shift null (optionally on a subset of fit rows).

    Data are epoch-centered and every voxel is circularly shifted *within each epoch* by its own
    random offset: each voxel keeps its spectrum and variance, cross-voxel covariance is destroyed.
    (Shifting across the encounter would turn the step into randomly timed steps that correlate by
    chance, which badly inflates the null.) A PC is significant if its eigenvalue fraction exceeds
    the null's 95th percentile at the same index; the reported rank is the leading significant run.
    """
    rng = np.random.default_rng(seed)
    M, idx, w = d.design(rows, weighting, center='epoch')
    n, V = M.shape
    k = int(min(k, n - 1, V - 1))
    tot = float((M.astype(np.float64) ** 2).sum())
    _, s, _ = randomized_svd(M, k, n_iter=5, random_state=seed)
    real = s ** 2 / tot
    ep = d.epoch[idx]
    segs = [np.flatnonzero(ep == e) for e in np.unique(ep)]
    nulls = []
    for i in range(n_shuffles):
        Ms = np.empty_like(M)
        for seg in segs:
            m = len(seg)
            ar = np.arange(m)[:, None]
            shifts = rng.integers(0, m, V)
            sub = M[seg]
            for c0 in range(0, V, 4096):                   # chunked: index array stays small
                c1 = min(V, c0 + 4096)
                rowi = (ar - shifts[None, c0:c1]) % m
                Ms[seg, c0:c1] = np.take_along_axis(sub[:, c0:c1], rowi, axis=0)
        _, sn, _ = randomized_svd(Ms, k, n_iter=3, random_state=seed + i + 1)
        nulls.append(sn ** 2 / tot)
        del Ms
    nulls = np.stack(nulls)
    p95 = np.percentile(nulls, 95, 0)
    sig = real > p95
    n_sig = int(np.argmin(sig)) if not sig.all() else len(sig)
    return {'eig_frac': real, 'null_mean': nulls.mean(0), 'null95': p95, 'n_significant': n_sig,
            'participation_ratio': participation_ratio(real)}


def participation_ratio(eig) -> float:
    e = np.asarray(eig, float)
    return float(e.sum() ** 2 / max((e ** 2).sum(), 1e-24))


# ======================================================================== cross-validated reconstruction
def bicv_r2(d: DimRedData, S: np.ndarray, rows: np.ndarray, center: str = 'global', X: Optional[np.ndarray] = None):
    """Bi-cross-validated reconstruction of held-out rows with maps S (k, V): time courses are
    estimated from voxel half A and used to predict half B (and vice versa), so a map can only
    help by capturing structure shared across distant voxels.

    Args:
        X: optional precomputed ``d.scaled(rows, center=center)`` (reuse across many S).

    Returns:
        r2_total float, r2_vox (V,) per-voxel R^2
    """
    if X is None:
        X = d.scaled(np.flatnonzero(rows), center=center)
    X = X.astype(np.float64, copy=False)
    pred = np.zeros_like(X)
    Sr = np.vstack([S.real, S.imag]) if np.iscomplexobj(S) else S
    Sr = Sr.astype(np.float64)
    scored = d.spatial_half >= 0
    for h in (0, 1):
        src = d.spatial_half == h
        dst = d.spatial_half == 1 - h                            # guard voxels are never scored
        P = np.linalg.pinv(Sr[:, src])                          # (Vsrc, k)
        pred[:, dst] = (X[:, src] @ P) @ Sr[:, dst]
    res = ((X - pred) ** 2).sum(0)
    ss = (X ** 2).sum(0)
    r2v = np.where(scored, 1 - res / np.maximum(ss, 1e-12), np.nan)
    return 1 - res[scored].sum() / max(ss[scored].sum(), 1e-12), r2v


def cv_rank_curve(d: DimRedData, ranks, n_folds: int = 2, weighting: Optional[str] = None,
                  seed: int = 0) -> dict:
    """Held-out bi-CV R^2 of PCA vs rank, overall and per epoch, plus the noise ceiling.

    The ceiling is the explainable fraction 1 - noise_var/total_var on test rows, using the
    per-voxel noise of the fitted band (scaled units: noise_sigma/scale)."""
    ranks = sorted(set(int(r) for r in ranks))
    out = {'ranks': ranks, 'joint': np.zeros(len(ranks)), 'pre': np.zeros(len(ranks)),
           'post': np.zeros(len(ranks)), 'ceiling': {}}
    cnt = {'joint': 0, 'pre': 0, 'post': 0}
    for fold in range(n_folds):
        tr, te = d.split_rows(fold, n_folds)
        if tr.sum() < 10 or te.sum() < 10:
            continue
        # plain PCA: a union fit returns at most union_dim components, which would silently
        # flatten the curve above that rank
        pca = fit_pca(d, max(ranks), weighting=weighting or 'none', rows=tr, seed=seed)
        for key, rows, center in (('joint', te, 'global'), ('pre', te & (d.epoch == 0), 'epoch'),
                                  ('post', te & (d.epoch == 1), 'epoch')):
            if rows.sum() < 5:
                continue
            X = d.scaled(np.flatnonzero(rows), center=center).astype(np.float64)
            for i, r in enumerate(ranks):
                out[key][i] += bicv_r2(d, pca.spatial_scaled[:r], rows, center, X=X)[0]
            cnt[key] += 1
            nv = ((d.noise_sigma / d.scale) ** 2).sum()
            out['ceiling'][key] = out['ceiling'].get(key, 0) + (1 - nv / max((X ** 2).sum(1).mean(), 1e-12))
    for key in ('joint', 'pre', 'post'):
        if cnt[key]:
            out[key] /= cnt[key]
            out['ceiling'][key] /= cnt[key]
    out['best_rank'] = int(ranks[int(np.argmax(out['joint']))])
    return out


# ======================================================================== split-half / bootstrap
def split_half(d: DimRedData, fitter: Callable[[DimRedData, np.ndarray], Decomposition], ref: Decomposition) -> dict:
    """Refit on the two halves of alternating time blocks; match each half to ``ref``.

    Returns per-component spatial |r| (half-vs-half, matched through ref), temporal r on all
    frames (both halves' time courses are projections over the same frames, so this is a
    consistency check rather than an independent test; use ``spatial_r``), and principal angles
    (deg) between the two halves' real subspaces.
    """
    halves = []
    for fold in (0, 1):
        tr, _ = d.split_rows(fold, 2)
        halves.append(fitter(d, tr))
    pa, _ = match_components(ref.spatial_scaled, halves[0].spatial_scaled)
    pb, _ = match_components(ref.spatial_scaled, halves[1].spatial_scaled)
    k = ref.k
    rs, rt = np.zeros(k), np.zeros(k)
    for i in range(k):
        if pa[i] < 0 or pb[i] < 0:
            continue
        a = halves[0].spatial_scaled[pa[i]]
        b = halves[1].spatial_scaled[pb[i]]
        rs[i] = abs(_corr(np.abs(a) if np.iscomplexobj(a) else a, np.abs(b) if np.iscomplexobj(b) else b))
        ta, tb = halves[0].temporal[:, pa[i]], halves[1].temporal[:, pb[i]]
        rt[i] = abs(_corr(np.abs(ta) if np.iscomplexobj(ta) else ta, np.abs(tb) if np.iscomplexobj(tb) else tb))
    Qa = _real_basis(halves[0].spatial_scaled)
    Qb = _real_basis(halves[1].spatial_scaled)
    ang = np.degrees(subspace_angles(Qa, Qb))
    return {'spatial_r': rs, 'temporal_r': rt, 'principal_angles_deg': np.sort(ang)}


def bootstrap_stability(d: DimRedData, fitter: Callable[[DimRedData, np.ndarray], Decomposition],
                        ref: Decomposition, n_boot: int = 20, seed: int = 0) -> dict:
    """Block bootstrap over time blocks (duplicated blocks enter as repeated rows); each refit is
    matched to ``ref``. Returns median and 10th-percentile matched |r| per component."""
    rng = np.random.default_rng(seed)
    blocks = d.time_block
    ub = np.unique(blocks[blocks >= 0])
    rs = []
    for b in range(n_boot):
        pick = rng.choice(ub, len(ub), replace=True)
        rows = np.concatenate([np.flatnonzero(blocks == u) for u in pick])
        dec = fitter(d, rows)
        _, r = match_components(ref.spatial_scaled, dec.spatial_scaled)
        rs.append(r)
    rs = np.stack(rs)
    return {'median_r': np.median(rs, 0), 'p10_r': np.percentile(rs, 10, 0), 'all_r': rs}


# ======================================================================== epoch capture
def epoch_capture(d: DimRedData, ranks, weightings=('none', 'equal_variance', 'union'),
                  n_folds: int = 2, seed: int = 0) -> dict:
    """How well does a JOINT subspace capture each epoch's held-out structure, compared with a
    subspace fitted on that epoch alone? (bi-CV R^2 on epoch-centered test rows of the epoch)

    Returns {weighting: {epoch: (len(ranks),) ratio joint/epoch-only}}, the raw R^2 values and
    principal angles between the epoch-only and joint subspaces at the largest rank.
    """
    ranks = sorted(set(int(r) for r in ranks))
    K = max(ranks)
    res = {'ranks': ranks, 'ratio': {}, 'r2_joint': {}, 'r2_epoch_only': {}, 'angles_deg': {}}
    for e in EPOCHS:
        res['r2_epoch_only'][e] = np.zeros(len(ranks))
    for wname in weightings:
        res['ratio'][wname] = {e: np.zeros(len(ranks)) for e in EPOCHS}
        res['r2_joint'][wname] = {e: np.zeros(len(ranks)) for e in EPOCHS}
        res['angles_deg'][wname] = {}
    n_ok = 0
    for fold in range(n_folds):
        tr, te = d.split_rows(fold, n_folds)
        if tr.sum() < 10:
            continue
        n_ok += 1
        joint = {w: fit_pca(d, K, weighting=w, rows=tr, seed=seed) for w in weightings}
        for e in EPOCHS:
            ce = 0 if e == 'pre' else 1
            tr_e, te_e = tr & (d.epoch == ce), te & (d.epoch == ce)
            if tr_e.sum() < 10 or te_e.sum() < 5:
                continue
            Ke = int(min(K, tr_e.sum() - 2))
            only = fit_pca(d, Ke, weighting='none', rows=tr_e, seed=seed)
            Xe = d.scaled(np.flatnonzero(te_e), center='epoch').astype(np.float64)
            r2_only = np.array([bicv_r2(d, only.spatial_scaled[:min(r, Ke)], te_e, 'epoch', X=Xe)[0] for r in ranks])
            res['r2_epoch_only'][e] += r2_only
            for w in weightings:
                kw = joint[w].k                                 # union fits can hold fewer than K dims
                r2j = np.array([bicv_r2(d, joint[w].spatial_scaled[:min(r, kw)], te_e, 'epoch', X=Xe)[0] for r in ranks])
                res['r2_joint'][w][e] += r2j
                res['angles_deg'][w][e] = np.degrees(subspace_angles(
                    _real_basis(only.spatial_scaled[:min(K, Ke)]), _real_basis(joint[w].spatial_scaled[:K])))
    for e in EPOCHS:
        res['r2_epoch_only'][e] /= max(n_ok, 1)
        for w in weightings:
            res['r2_joint'][w][e] /= max(n_ok, 1)
            with np.errstate(all='ignore'):
                res['ratio'][w][e] = res['r2_joint'][w][e] / np.maximum(res['r2_epoch_only'][e], 1e-9)
    return res


# ======================================================================== artifact screens
def qc_confounds(d: DimRedData, dec: Decomposition, hp_s: float = 60.0) -> dict:
    """|corr| of each time course (|c| for complex) with each preprocessing QC trace.

    ``r`` uses the raw traces; ``r_hp`` uses traces high-passed at 1/``hp_s`` Hz, which is what
    the artifact flags use: slow trends (bleaching vs a sustained 5-HT rise) correlate trivially and
    say nothing about artifacts, while a shared fast fluctuation does. Only ``ARTIFACT_QC`` traces
    flag; global GFP is the population sensor signal itself and bleach curves are pure trends.
    """
    from g5ht_processing.preproc.temporal import highpass
    names = [k for k, v in d.qc.items() if v is not None and np.nanstd(v) > 0]
    k = dec.k
    R = np.full((k, len(names)), np.nan)
    Rh = np.full((k, len(names)), np.nan)
    rows = d.fit_rows
    TC = np.abs(dec.temporal) if np.iscomplexobj(dec.temporal) else dec.temporal
    TCh = highpass(np.where(rows[:, None], TC, np.nan).astype(np.float32), d.fps, 1.0 / hp_s)
    for j, nm in enumerate(names):
        q = np.asarray(d.qc[nm], float)[:d.T]
        qh = highpass(np.where(rows, q, np.nan).astype(np.float32), d.fps, 1.0 / hp_s)
        for i in range(k):
            R[i, j] = _corr(TC[rows, i], q[rows])
            Rh[i, j] = _corr(TCh[rows, i], qh[rows])
    return {'names': names, 'r': R, 'r_hp': Rh}


def spatial_screens(d: DimRedData, dec: Decomposition) -> dict:
    """Edge index (|map|^2-weighted distance to the tissue boundary / mean distance) and the
    spatial correlation of the map (SNR units, |.|) with the preprocessing registration-instability
    map (RFP excess noise): a component living where registration is poor is suspect."""
    dist = distance_to_boundary_um(d)
    A = np.abs(dec.spatial_scaled)
    w = np.abs(dec.spatial(d)) ** 2
    edge = (w @ dist) / np.maximum(w.sum(1), 1e-12) / max(dist.mean(), 1e-12)
    inst = d.voxel_qc.get('rfp_excess') if d.voxel_qc else None
    ir = np.array([_corr(a, inst) for a in A]) if inst is not None else np.full(dec.k, np.nan)
    return {'edge_ratio': edge, 'instability_r': ir}


def spectral_screens(d: DimRedData, dec: Decomposition, cutoff_hz: Optional[float] = 0.3) -> dict:
    """Fraction of each time course's power below 0.005 Hz (drift) and above 0.8*cutoff."""
    rows = d.fit_rows
    lo, hi = [], []
    for i in range(dec.k):
        x = dec.temporal[:, i]
        x = np.abs(x) if np.iscomplexobj(x) else x
        x = np.nan_to_num(x[rows] - np.nanmean(x[rows]))
        f, p = welch(x, fs=d.fps, nperseg=min(256, len(x)))
        tot = p.sum() + 1e-24
        lo.append(p[f < 0.005].sum() / tot)
        hi.append(p[f > 0.8 * cutoff_hz].sum() / tot if cutoff_hz else 0.0)
    return {'drift_frac': np.array(lo), 'hf_frac': np.array(hi)}


def flag_posture(dec: Decomposition, qc: dict) -> list:
    """Per component: posture traces its high-passed time course follows (|r| > SUSPECT['posture_abs_r']).
    A separate class from the artifact flags: posture-coupled components can be biology (5-HT follows
    turning / pumping) or deformation; the report shows them, nothing deletes them."""
    from .constants import POSTURE_QC
    out = [[] for _ in range(dec.k)]
    R = qc.get('r_hp')
    if R is None or not R.size:
        return out
    for i in range(dec.k):
        for j, nm in enumerate(qc['names']):
            if nm in POSTURE_QC and abs(R[i, j]) > SUSPECT['posture_abs_r']:
                out[i].append(f'{nm} r_hp={R[i, j]:+.2f}')
    return out


def flag_suspect(dec: Decomposition, qc: dict, spatial: dict, reliability: Optional[dict] = None) -> list:
    """Per component, a list of reasons it may be an artifact or unreliable (empty = OK)."""
    from .constants import ARTIFACT_QC
    flags = [[] for _ in range(dec.k)]
    R = qc.get('r_hp')
    if R is not None and R.size:
        for i in range(dec.k):
            for j, nm in enumerate(qc['names']):
                if nm in ARTIFACT_QC and abs(R[i, j]) > SUSPECT['qc_abs_r']:
                    flags[i].append(f'QC:{nm} r_hp={R[i, j]:+.2f}')
    for i in range(dec.k):
        if spatial['edge_ratio'][i] < SUSPECT['edge_ratio']:
            flags[i].append(f'edge-dominated ({spatial["edge_ratio"][i]:.2f})')
        ir = spatial.get('instability_r', [np.nan] * dec.k)[i]
        if np.isfinite(ir) and ir > SUSPECT['instability_r']:
            flags[i].append(f'follows registration-instability map (r={ir:.2f})')
    if reliability:
        sh = reliability.get('split_half', {}).get('spatial_r')
        bs = reliability.get('bootstrap', {}).get('median_r')
        for i in range(dec.k):
            if sh is not None and i < len(sh) and sh[i] < SUSPECT['split_half_r']:
                flags[i].append(f'split-half r={sh[i]:.2f}')
            if bs is not None and i < len(bs) and bs[i] < SUSPECT['bootstrap_r']:
                flags[i].append(f'bootstrap r={bs[i]:.2f}')
    return flags


# ======================================================================== parcels: choose K
def parcel_k_sweep(d: DimRedData, ks, embed_k: int = 20, seed: int = 0, min_ari: float = 0.5) -> dict:
    """Parcellation granularity. For each K: held-out leave-one-out prediction (every voxel's test
    time course predicted from the mean of the OTHER voxels in its parcel, gain fitted on train),
    homogeneity, and split-half reproducibility (adjusted Rand index between parcellations fitted on
    the two halves of the recording). best_k = finest K with ARI >= ``min_ari``."""
    from .methods import ward_labels
    from sklearn.metrics import adjusted_rand_score
    ks = sorted(set(int(k) for k in ks if k < d.V))
    r2 = {k: [] for k in ks}
    hom = {k: [] for k in ks}
    fold_labels = []
    for fold in (0, 1):
        tr, te = d.split_rows(fold, 2)
        pca = fit_pca(d, embed_k, rows=tr, seed=seed)
        emb = (pca.spatial_scaled.T * pca.extras['sv'][None]).astype(np.float32)
        labs = ward_labels(d, emb, ks)
        fold_labels.append(labs)
        Xtr = d.scaled(np.flatnonzero(tr), center='rows').astype(np.float64)
        Xte = d.scaled(np.flatnonzero(te), center='rows').astype(np.float64)
        for k in ks:
            lab = labs[min(k, d.V - 1)]
            K = lab.max() + 1
            cnt = np.bincount(lab, minlength=K).astype(float)

            def loo(X):
                sums = np.zeros((X.shape[0], K))
                np.add.at(sums.T, lab, X.T)
                own = sums[:, lab]
                n = cnt[lab]
                with np.errstate(all='ignore'):
                    return np.where(n > 1, (own - X) / np.maximum(n - 1, 1), np.nan)
            mtr, mte = loo(Xtr), loo(Xte)
            with np.errstate(all='ignore'):
                g = (mtr * Xtr).sum(0) / np.maximum((mtr ** 2).sum(0), 1e-12)
                pred = mte * g[None]
                ok = np.isfinite(pred).all(0)
                r2[k].append(1 - ((Xte[:, ok] - pred[:, ok]) ** 2).sum() / max((Xte[:, ok] ** 2).sum(), 1e-12))
                rr = (mte * Xte).sum(0) / np.sqrt((mte ** 2).sum(0) * (Xte ** 2).sum(0))
                hom[k].append(float(np.nanmean(rr)))
    r2m = np.array([np.mean(r2[k]) for k in ks])
    ari = np.array([adjusted_rand_score(fold_labels[0][min(k, d.V - 1)], fold_labels[1][min(k, d.V - 1)])
                    if len(fold_labels) == 2 else np.nan for k in ks])
    # held-out LOO R^2 keeps rising on spatially smooth fields, so K is the FINEST parcellation
    # that is reproducible across independent halves (ARI >= min_ari) AND predicts held-out voxels
    # within `r2_tol` of the best K (no gain in prediction -> no finer parcels). Without any
    # reproducible K the max-ARI K is reported and flagged.
    r2_tol = 0.02
    good_r2 = r2m >= np.nanmax(r2m) - r2_tol if np.isfinite(r2m).any() else np.ones(len(ks), bool)
    ok = np.flatnonzero((ari >= min_ari) & good_r2)
    if not ok.size:
        ok = np.flatnonzero(ari >= min_ari)
    reproducible = bool(ok.size)
    best = int(ks[ok[-1]]) if ok.size else int(ks[int(np.nanargmax(ari))])
    return {'ks': ks, 'loo_r2': r2m, 'homogeneity': np.array([np.mean(hom[k]) for k in ks]),
            'split_half_ari': ari, 'min_ari': min_ari, 'best_k': best, 'reproducible': reproducible,
            'r2_tol': r2_tol}


# ======================================================================== DMD predictive check
def _horizon_pairs(Z: np.ndarray, ok: np.ndarray, delays: int, h: int):
    """Delay vectors x(t) and x(t+h) for t where frames t-d+1 .. t+h are all good."""
    T, r = Z.shape
    ts = [t for t in range(delays - 1, T - h) if ok[t - delays + 1:t + h + 1].all()]
    ts = np.asarray(ts, int)
    if ts.size == 0:
        return np.zeros((r * delays, 0)), np.zeros((r * delays, 0))

    def stack(tt):
        return np.concatenate([Z[tt - j] for j in range(delays)], axis=1).T
    return stack(ts), stack(ts + h)


def dmd_predictive(d: DimRedData, pca: Decomposition, rank: int, delays: int = 1, tls: bool = True,
                   horizon_s: float = 5.0) -> dict:
    """Held-out h-step-ahead prediction in the PCA subspace (h = horizon_s): DMD operator A^h vs
    persistence (z(t+h) = z(t)) vs independent AR(1) per coordinate. At ~2 vol/s with slow signals,
    one step ahead is trivially predicted by persistence; a multi-second horizon tests dynamics."""
    from .methods import _delay_embed, dmd_core
    h = max(1, int(round(horizon_s * d.fps)))
    good = np.isfinite(pca.temporal[:, :rank]).all(1)
    Z = np.nan_to_num(pca.temporal[:, :rank].astype(np.float64))
    out = {'dmd': [], 'persistence': [], 'ar1': [], 'horizon_steps': h}
    for fold in (0, 1):
        tr, te = d.split_rows(fold, 2)
        X0, X1, _ = _delay_embed(Z, tr & good, delays)
        Y0, Yh = _horizon_pairs(Z, te & good, delays, h)
        if X0.shape[1] < 3 * rank * delays or Y0.shape[1] < 5:
            continue
        _, _, A = dmd_core(X0, X1, None, tls)
        Ah = np.linalg.matrix_power(A, h)
        n = rank
        P = (Ah @ Y0)[:n].real
        tgt = Yh[:n]
        ss = ((tgt - tgt.mean(1, keepdims=True)) ** 2).sum()
        out['dmd'].append(1 - ((tgt - P) ** 2).sum() / ss)
        out['persistence'].append(1 - ((tgt - Y0[:n]) ** 2).sum() / ss)
        a = (X1[:n] * X0[:n]).sum(1) / np.maximum((X0[:n] ** 2).sum(1), 1e-12)
        out['ar1'].append(1 - ((tgt - (a ** h)[:, None] * Y0[:n]) ** 2).sum() / ss)
    return {k: (float(np.mean(v)) if v else np.nan) if isinstance(v, list) else v for k, v in out.items()}


# ======================================================================== rank selection
def svca_rank(s: dict) -> int:
    """Rank from one SVCA result: the number of individually reliable dimensions, unless that count
    saturates at n_comp (abundant spatially-shared structure, typical of real data), in which case
    the 95%-plateau rank. Low-variance but reliable components are kept whenever they are
    identifiable; the plateau caps the rank only when reliability alone cannot."""
    if not s or not len(s.get('reliable', [])):
        return 0
    return int(s['n_plateau'] if s.get('saturated') else s['n_reliable'])


def epoch_rank(d: DimRedData, svca_e: dict, epoch: str, cfg, seed: int = 0) -> dict:
    """Rank an epoch contributes to the union PCA. Trusted (``svca_rank``) only when the epoch has
    at least ``cfg.min_epoch_s`` of good frames; a short epoch (worm001: 132 pre-encounter frames
    saturate SVCA at 40 dims with 20% shared variance) is capped at
    ``min(svca_rank, parallel-analysis rank on the epoch, n_frames // 10)``."""
    rows = d.epoch_rows(epoch)
    n = int(rows.sum())
    r_svca = svca_rank(svca_e)
    out = {'svca': r_svca, 'n_frames': n, 'seconds': n / d.fps, 'trusted': n / d.fps >= cfg.min_epoch_s}
    if n < 12 or r_svca == 0:
        out['rank'] = 0 if n < 12 else r_svca
        return out
    if out['trusted']:
        out['rank'] = r_svca
        return out
    pa = shuffle_null(d, min(cfg.max_rank, n - 2), min(cfg.n_shuffles, 10), seed=seed, rows=rows)['n_significant']
    out['parallel_analysis'] = int(pa)
    out['rank'] = int(max(1, min(r_svca, max(pa, 1), n // 10)))
    return out


def choose_rank(svca_joint: dict, svca_epochs: Dict[str, dict], null: dict, cfg) -> dict:
    """Analysis rank from the SVCA plateau ranks (smallest rank holding 95% of the reliable
    variance), taking the max over joint / pre / post. Each epoch is centered separately, so the
    encounter step cannot swamp small within-epoch structure. The count of individually reliable
    dimensions (n_reliable) is reported as the reliable dimensionality; on real data it is often
    large (>= n_comp, "saturated") because much spatially shared structure exists, so it is not
    a usable analysis rank by itself."""
    if cfg.rank:
        return {'rank': int(cfg.rank), 'rule': 'fixed'}
    cands = {'joint': svca_rank(svca_joint)}
    for e, s in svca_epochs.items():
        cands[e] = svca_rank(s) if not isinstance(s, dict) or 'rank' not in s else int(s['rank'])
    cands['parallel_analysis'] = int(null.get('n_significant', 0))
    r = int(np.clip(max(cands.values()), cfg.min_rank, cfg.max_rank))
    return {'rank': r, 'rule': 'max over (joint SVCA plateau, capped epoch ranks, parallel analysis)',
            'candidates': cands,
            'reliable_dimensionality': {'joint': svca_joint.get('n_reliable'),
                                        **{e: s.get('n_reliable') for e, s in svca_epochs.items()}},
            'saturated': bool(svca_joint.get('saturated')), 'parallel_analysis': null.get('n_significant')}


def _corr(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def dmd_rank_sweep(d: DimRedData, pca: Decomposition, ranks=(2, 3, 4, 6, 8, 10, 12, 16, 20), delays: int = 1,
                   tls: bool = True, horizon_s: float = 5.0) -> dict:
    """Choose the DMD rank by held-out ``horizon_s``-ahead prediction gain over the better of
    persistence and independent AR(1). Ranks with no gain fit noise modes (spurious frequencies /
    growth rates)."""
    ranks = [int(r) for r in ranks if r <= pca.k]
    rows = []
    for r in ranks:
        try:
            p = dmd_predictive(d, pca, r, delays, tls, horizon_s)
        except Exception:  # noqa: BLE001
            p = {'dmd': np.nan, 'persistence': np.nan, 'ar1': np.nan}
        rows.append(p)
    dmd = np.array([p['dmd'] for p in rows])
    base = np.array([max(p['persistence'], p['ar1']) for p in rows])
    gain = dmd - base
    ok = np.isfinite(gain)
    best = int(ranks[int(np.nanargmax(np.where(ok, gain, -np.inf)))]) if ok.any() else min(ranks)
    return {'ranks': ranks, 'dmd_r2': dmd, 'baseline_r2': base, 'gain': gain, 'best_rank': best,
            'horizon_s': horizon_s,
            'any_gain': bool(np.nanmax(gain) > 0) if ok.any() else False}


# ======================================================================== spatial-scale sweep
def scale_sweep(inputs: dict, cfg, sigmas=None, seed: int = 0, n_top: int = 8, parcel_k: int = 25,
                verbose: bool = True) -> dict:
    """Choose the spatial smoothing scale by held-out reproducibility.

    For every sigma (um): build the data (smoothing + auto pooling), then SVCA shared variance
    (joint), split-half spatial |r| of the top ``n_top`` PCs (plain PCA per half), and the
    split-half ARI of a ``parcel_k`` Ward parcellation. The chosen sigma is the smallest whose mean
    top-PC split-half r is within 5% of the best (no more blur than reproducibility demands).
    """
    from .data import from_inputs
    from .methods import fit_pca, ward_labels
    from sklearn.metrics import adjusted_rand_score
    sigmas = list(cfg.scale_sweep if sigmas is None else sigmas)
    out = {'sigma_um': sigmas, 'n_voxels': [], 'pool': [], 'shared_frac': [], 'split_half_r': [],
           'split_half_r_top': [], 'parcel_ari': []}
    for sg in sigmas:
        d = from_inputs(inputs, cfg, smooth_um=float(sg), verbose=False)
        nc = int(min(cfg.max_rank, 20, d.fit_rows.sum() - 2, d.V - 1))
        sv = svca(d, nc, seed=seed)
        halves, labs = [], []
        for fold in (0, 1):
            tr, _ = d.split_rows(fold, 2)
            p = fit_pca(d, min(n_top, nc), weighting='none', rows=tr, seed=seed)
            halves.append(p)
            emb = (p.spatial_scaled.T * p.extras['sv'][None]).astype(np.float32)
            labs.append(ward_labels(d, emb, [parcel_k])[min(parcel_k, d.V - 1)])
        _, r = match_components(halves[0].spatial_scaled, halves[1].spatial_scaled)
        ari = float(adjusted_rand_score(labs[0], labs[1]))
        out['n_voxels'].append(int(d.V))
        out['pool'].append(list(d.pool))
        out['shared_frac'].append(float(sv['shared_frac']))
        out['split_half_r'].append(r.tolist())
        out['split_half_r_top'].append(float(np.mean(r)))
        out['parcel_ari'].append(ari)
        if verbose:
            print(f'[dimred] scale sweep sigma={sg:g} um: {d.V} voxels, pool {d.pool}, shared {sv["shared_frac"]:.2f}, '
                  f'split-half r {np.mean(r):.2f}, parcel ARI {ari:.2f}', flush=True)
        del d
    score = np.asarray(out['split_half_r_top'])
    best = float(np.nanmax(score))
    ok = np.flatnonzero(score >= 0.95 * best)
    out['chosen_sigma_um'] = float(sigmas[int(ok[0])]) if ok.size else float(sigmas[int(np.nanargmax(score))])
    out['rule'] = 'smallest sigma whose mean split-half r of the top PCs is within 5% of the best'
    return out


# ======================================================================== NMF: choose K
def nmf_k_sweep(d: DimRedData, ks, restarts: int = 1, seed: int = 0, min_r: float = 0.8) -> dict:
    """K for NMF = the largest K whose maps reproduce across the two halves of the recording
    (mean Hungarian-matched |r| >= ``min_r``); ``best_k`` is None when no K does (the window
    carries no reproducible non-negative structure: no NMF is fitted)."""
    from .methods import fit_nmf
    ks = sorted(set(int(k) for k in ks if k < min(d.V, int(d.fit_rows.sum()) - 1)))
    rs = []
    for K in ks:
        halves = []
        for fold in (0, 1):
            tr, _ = d.split_rows(fold, 2)
            halves.append(fit_nmf(d, K, rows=tr, restarts=restarts, seed=seed))
        _, r = match_components(halves[0].spatial_scaled, halves[1].spatial_scaled)
        rs.append(float(np.mean(r)))
    rs = np.asarray(rs)
    ok = np.flatnonzero(rs >= min_r)
    best = int(ks[ok[-1]]) if ok.size else None
    return {'ks': ks, 'split_half_r': rs, 'min_r': min_r, 'best_k': best,
            'best_k_any': int(ks[int(np.argmax(rs))]) if len(ks) else None}
