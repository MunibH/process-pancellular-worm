"""Body posture per confocal volume (from the NIR results) and its coupling to the 5-HT kymograph.

Posture is a *diagnostic*, never a nuisance regressor: behaviour correlates with real 5-HT dynamics, so
regressing posture out of the signal would remove biology. What this module provides:

* ``posture_signals(out_dir, T)``: angles along the spline (T, 100), their eigenworm projections (T, 4),
  head / body curvature and angular velocity (T,), read directly from ``nir/nir_rez.h5`` and
  ``nir/sync_results.h5`` with h5py (the full NIR loader unstacks six per-frame datasets into Python lists
  and is slow). The angle matrix is read once per dataset in stage B and persisted as ``beh_posture_*``;
  downstream code reads the zarr, never the h5 (a cold Lustre read of ``per_frame/angles`` takes minutes).
* ``coupling_index(kymo, angles, fps, frame_ok, encounter)``: how much of the A-P pattern of the signal
  follows posture, with a circular-shift null. A GFP-control worm sits at the null; a sensor worm above it
  carries a posture-locked pattern that is either biology or deformation (the report shows both).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np


def _circ_mean(a: np.ndarray, axis: int = 0) -> np.ndarray:
    with np.errstate(all='ignore'):
        c = np.nanmean(np.cos(a), axis=axis)
        s = np.nanmean(np.sin(a), axis=axis)
    out = np.arctan2(s, c)
    out[~(np.isfinite(c) & np.isfinite(s))] = np.nan
    return out


def aggregate_frames(values: np.ndarray, confocal_to_nir, T: int, circular: bool = False) -> np.ndarray:
    """Mean (or circular mean) of per-NIR-frame values over the NIR frames of every confocal volume.

    Args:
        values: (N,) or (N, d).
        confocal_to_nir: sequence of index arrays (one per volume).
    Returns:
        (T,) or (T, d) float32, NaN where a volume has no NIR frames.
    """
    v = np.asarray(values, float)
    d = v.shape[1] if v.ndim == 2 else 0
    out = np.full((T, d) if d else (T,), np.nan, np.float32)
    for t in range(min(T, len(confocal_to_nir))):
        idx = np.asarray(confocal_to_nir[t], int)
        idx = idx[(idx >= 0) & (idx < len(v))]
        if idx.size == 0:
            continue
        sub = v[idx]
        with np.errstate(all='ignore'):
            out[t] = _circ_mean(sub, 0) if circular else np.nanmean(sub, 0)
    return out


def posture_signals(out_dir: str, T: int, n_pc: int = 4) -> Optional[dict]:
    """{'posture_angles' (T,100), 'posture_pc' (T,n_pc), 'posture_head_curv', 'posture_body_curv',
    'posture_angvel' (T,)} or None when the NIR results are missing."""
    import h5py
    rez = os.path.join(out_dir, 'nir', 'nir_rez.h5')
    sync = os.path.join(out_dir, 'nir', 'sync_results.h5')
    if not (os.path.exists(rez) and os.path.exists(sync)):
        return None
    try:
        with h5py.File(sync, 'r') as f:
            c2n = [np.asarray(f['confocal_to_nir'][i]) for i in range(f['confocal_to_nir'].shape[0])]
        with h5py.File(rez, 'r') as f:
            ang = np.asarray(f['per_frame/angles'][...], float)                  # (N, 100)
            valid = np.asarray(f['valid_mask'][...], bool) if 'valid_mask' in f else np.isfinite(ang).all(1)
            mean_ = np.asarray(f['pca/mean_'][...], float) if 'pca/mean_' in f else np.nanmean(ang[valid], 0)
            comps = np.asarray(f['pca/components_'][...], float)[:n_pc] if 'pca/components_' in f else None
            post = {}
            for k in ('head_curvature', 'body_curvature', 'angular_velocity'):
                if f'posture/{k}' in f:
                    post[k] = np.asarray(f[f'posture/{k}'][...], float)
    except Exception as e:  # noqa: BLE001
        print(f'[posture] could not read NIR posture ({type(e).__name__}: {e})')
        return None
    ang = np.where(valid[:, None], ang, np.nan)
    out = {'posture_angles': aggregate_frames(ang, c2n, T, circular=True)}
    if comps is not None:
        pc = np.where(valid[:, None], np.nan_to_num(ang - mean_[None]) @ comps.T, np.nan)
        out['posture_pc'] = aggregate_frames(pc, c2n, T)
    for k, name in (('head_curvature', 'posture_head_curv'), ('body_curvature', 'posture_body_curv'),
                    ('angular_velocity', 'posture_angvel')):
        if k in post:
            out[name] = aggregate_frames(post[k], c2n, T)
    return out


def _hp(x: np.ndarray, fps: float, hz: float = 1 / 60.0) -> np.ndarray:
    from .temporal import highpass
    return highpass(np.asarray(x, np.float32), fps, hz)


def coupling_index(kymo: np.ndarray, angles: np.ndarray, fps: float, frame_ok: np.ndarray,
                   encounter: Optional[int] = None, n_null: int = 30, seed: int = 0) -> dict:
    """Posture coupling of the signal's A-P pattern.

    Args:
        kymo: (T, W) signal per A-P bin (e.g. D-V mean of the z-MIP of dR/R0).
        angles: (T, S) body angles per segment (head first).
    Per bin: the kymograph row minus the per-frame mean across bins (spatial pattern only), high-passed at
    1/60 Hz, correlated with every high-passed angle segment; max |r| over segments. Reported as the median
    and 90th percentile over bins, for all good frames, pre and post encounter, with a circular-shift null.
    Also ``frac_variance``: fraction of the pattern's variance explained by a ridge fit on the angle
    segments (held-out alternating 15-s blocks).
    """
    K = np.asarray(kymo, np.float32)
    A = np.asarray(angles, np.float32)
    T = K.shape[0]
    # keep A-P bins that are defined in most good frames (the edges of the field are all-NaN)
    good_frames = np.asarray(frame_ok, bool)
    with np.errstate(all='ignore'):
        bin_ok = np.isfinite(K[good_frames]).mean(0) >= 0.8 if good_frames.any() else np.zeros(K.shape[1], bool)
    K = K[:, bin_ok]
    ok = good_frames & np.isfinite(K).all(1) & np.isfinite(A).all(1)
    with np.errstate(all='ignore'):
        P = K - np.nanmean(K, axis=1, keepdims=True)
    P = np.where(ok[:, None], P, np.nan)
    A = np.where(ok[:, None], A, np.nan)
    Ph = _hp(P, fps)
    Ah = _hp(A, fps)
    rng = np.random.default_rng(seed)

    def stat(rows):
        X = Ph[rows]
        Y = Ah[rows]
        both = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
        X, Y = X[both], Y[both]
        n = X.shape[0]
        if n < 20:
            return None
        Xz = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
        Yz = (Y - Y.mean(0)) / np.maximum(Y.std(0), 1e-9)
        R = (Xz.T @ Yz) / n                                   # (W, S)
        best = np.nanmax(np.abs(R), axis=1)
        nulls = []
        for _ in range(n_null):
            sh = int(rng.integers(n // 4, max(n // 4 + 1, 3 * n // 4)))
            Rn = (Xz.T @ np.roll(Yz, sh, axis=0)) / n
            nulls.append(np.nanmax(np.abs(Rn), axis=1))
        nulls = np.stack(nulls)
        # held-out ridge: pattern ~ angles on alternating 15 s blocks
        blk = (np.arange(n) // max(4, int(round(15 * fps)))) % 2
        res_ss, tot_ss = 0.0, 0.0
        for fold in (0, 1):
            tr, te = blk != fold, blk == fold
            if tr.sum() < 10 or te.sum() < 5:
                continue
            G = Yz[tr].T @ Yz[tr] + 1e-2 * tr.sum() * np.eye(Yz.shape[1])
            B = np.linalg.solve(G, Yz[tr].T @ Xz[tr])
            pred = Yz[te] @ B
            res_ss += float(((Xz[te] - pred) ** 2).sum())
            tot_ss += float((Xz[te] ** 2).sum())
        return {'median': float(np.nanmedian(best)), 'p90': float(np.nanpercentile(best, 90)),
                'null_median': float(np.nanmedian(nulls)), 'null_p90': float(np.nanpercentile(nulls, 90)),
                'frac_variance': float(1 - res_ss / tot_ss) if tot_ss > 0 else None, 'n_frames': int(n),
                'n_bins': int(K.shape[1]), 'per_bin': best.astype(np.float32)}
    out = {'all': stat(ok)}
    if encounter is not None and 0 < encounter < T:
        fr = np.arange(T)
        out['pre'] = stat(ok & (fr < encounter))
        out['post'] = stat(ok & (fr >= encounter))
    return out


def summary_of(ci: Optional[dict]) -> Optional[dict]:
    if not ci:
        return None
    return {k: ({kk: vv for kk, vv in v.items() if kk != 'per_bin'} if v else None) for k, v in ci.items()}
