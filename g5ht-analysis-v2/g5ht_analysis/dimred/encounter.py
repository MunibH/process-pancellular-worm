"""Encounter-centred analyses: explicit 'coding directions' and peri-encounter summaries.

Coding directions (one per contrast) are per-voxel mean differences of the (noise-scaled) signal
between two windows around the food encounter:

    w_pre  = mean(pre-encounter approach window)   - mean(baseline window)
    w_post = mean(first seconds after the encounter) - mean(baseline window)
    w_post_orth = w_post with its projection on w_pre removed

Each is a 1-D direction in voxel space: its map says WHICH voxels change most in that window, and
projecting the whole recording on it gives one time course describing HOW MUCH the population
pattern of that window is present at every moment. The two directions are compared by their angle
and each gets a split-half spatial reliability (odd/even frames within the windows) and a
label-shuffle null for its norm.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import DimRedData
from .methods import Decomposition, _finish


def _window_rows(d: DimRedData, rel_s, enc: int) -> np.ndarray:
    a, b = rel_s
    fr = np.arange(d.T)
    lo = enc + int(round(a * d.fps))
    hi = enc + int(round(b * d.fps))
    return d.fit_rows & (fr >= lo) & (fr < hi)


def coding_windows(d: DimRedData, cfg) -> Optional[dict]:
    """{name: bool rows} for baseline / pre / post_onset, or None without an encounter."""
    enc = d.encounter_frame
    if enc is None:
        return None
    if cfg.baseline_s is not None:
        base = _window_rows(d, cfg.baseline_s, enc)
    elif d.baseline_window:
        st, sp = d.baseline_window
        base = d.fit_rows & (np.arange(d.T) >= st) & (np.arange(d.T) < sp)
    else:                                     # fallback: everything before the pre window
        base = d.fit_rows & (np.arange(d.T) < enc + int(round(cfg.pre_window_s[0] * d.fps)))
    pre = _window_rows(d, cfg.pre_window_s, enc)
    post = _window_rows(d, cfg.post_onset_s, enc)
    pre &= ~base                              # windows never overlap
    return {'baseline': base, 'pre': pre, 'post_onset': post}


def _mean_scaled(d: DimRedData, rows: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(rows)
    return d.scaled(idx).mean(0).astype(np.float64)


def _unit(v):
    n = float(np.linalg.norm(v))
    return (v / n if n > 0 else v), n


def _corr(a, b) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def coding_directions(d: DimRedData, cfg, seed: int = 0, min_frames: int = 6) -> Optional[Decomposition]:
    """Fit the coding directions (see module docstring). Returns a ``Decomposition`` with
    ``spatial_scaled`` = unit directions (3, V), ``temporal`` = projections (T, 3), and extras:
    ``diff_dRR0`` (3, V) raw mean differences in dR/R0 units, ``norm`` (3,) in SNR units,
    ``mean_abs_z`` (3,), ``angle_deg`` (pre vs post), ``split_half_r`` (3,), ``p_null`` (3,),
    ``null_norm95`` (3,), ``window_frames`` {name: [start, stop, n]}, ``psth`` (dR/R0 population
    mean around the encounter). None when there is no encounter or a window is too short."""
    win = coding_windows(d, cfg)
    if win is None:
        return None
    n = {k: int(v.sum()) for k, v in win.items()}
    if min(n.values()) < min_frames:
        print(f'[dimred] coding directions skipped: too few frames {n}')
        return None
    mb, mp, mo = (_mean_scaled(d, win[k]) for k in ('baseline', 'pre', 'post_onset'))
    w_pre, w_post = mp - mb, mo - mb
    u_pre, n_pre = _unit(w_pre)
    u_post, n_post = _unit(w_post)
    w_orth = w_post - float(w_post @ u_pre) * u_pre
    u_orth, n_orth = _unit(w_orth)
    cos = float(np.clip(u_pre @ u_post, -1, 1))
    angle = float(np.degrees(np.arccos(cos)))
    U = np.stack([u_pre, u_post, u_orth]).astype(np.float32)
    idx = np.flatnonzero(d.fit_rows)
    tc = np.full((d.T, 3), np.nan, np.float32)
    for i0 in range(0, len(idx), 512):
        r = idx[i0:i0 + 512]
        tc[r] = d.scaled(r) @ U.T

    # split-half reliability: odd/even frames inside every window
    rng = np.random.default_rng(seed)
    halves = []
    for h in (0, 1):
        sel = {k: np.zeros(d.T, bool) for k in win}
        for k, v in win.items():
            ii = np.flatnonzero(v)
            sel[k][ii[h::2]] = True
        if min(int(v.sum()) for v in sel.values()) < 3:
            halves = []
            break
        b, p, o = (_mean_scaled(d, sel[k]) for k in ('baseline', 'pre', 'post_onset'))
        wp, wo = p - b, o - b
        halves.append([wp, wo, wo - float(wo @ _unit(wp)[0]) * _unit(wp)[0]])
    sh = np.array([_corr(halves[0][i], halves[1][i]) for i in range(3)]) if halves else np.full(3, np.nan)

    # label-shuffle null for each norm (baseline vs window labels permuted among their frames)
    def null_norm(rows_a, rows_b, n_draw):
        pool_idx = np.flatnonzero(rows_a | rows_b)
        na = int(rows_a.sum())
        X = d.scaled(pool_idx).astype(np.float64)
        out = np.empty(n_draw)
        for j in range(n_draw):
            perm = rng.permutation(len(pool_idx))
            out[j] = np.linalg.norm(X[perm[na:]].mean(0) - X[perm[:na]].mean(0))
        return out
    n_draw = int(cfg.coding_null)
    nulls = [null_norm(win['baseline'], win['pre'], n_draw), null_norm(win['baseline'], win['post_onset'], n_draw)]
    nulls.append(nulls[1])                                        # orth shares the post null
    norms = np.array([n_pre, n_post, n_orth])
    p_null = np.array([(1 + (nl >= nv).sum()) / (1 + len(nl)) for nl, nv in zip(nulls, norms)])
    null95 = np.array([np.percentile(nl, 95) for nl in nulls])

    # peri-encounter population PSTH (dR/R0) for the figure
    enc = d.encounter_frame
    lo, hi = enc + int(round(cfg.peri_s[0] * d.fps)), enc + int(round(cfg.peri_s[1] * d.fps))
    fr = np.arange(max(lo, 0), min(hi, d.T))
    w = np.where(np.isfinite(d.weight) & (d.weight > 0), d.weight, 0.0)
    with np.errstate(all='ignore'):
        psth = (np.nan_to_num(d.Y[fr]) @ w) / max(w.sum(), 1e-12)
    psth[~d.fit_rows[fr]] = np.nan

    diff = np.stack([w_pre, w_post, w_orth]).astype(np.float32) * d.scale[None]
    dec = _finish(d, 'coding', U, temporal=tc, sign=None, order=False,
                  extras={'diff_dRR0': diff, 'norm': norms.astype(np.float32),
                          'mean_abs_z': np.array([np.abs(w_pre).mean(), np.abs(w_post).mean(), np.abs(w_orth).mean()], np.float32),
                          'angle_deg': angle, 'cos': cos, 'split_half_r': sh.astype(np.float32),
                          'p_null': p_null.astype(np.float32), 'null_norm95': null95.astype(np.float32),
                          'window_frames': {k: [int(np.flatnonzero(v)[0]), int(np.flatnonzero(v)[-1]) + 1, int(v.sum())]
                                            for k, v in win.items()},
                          'psth_frames': fr.astype(np.int32), 'psth_dRR0': psth.astype(np.float32)},
                  params={'pre_window_s': list(cfg.pre_window_s), 'post_onset_s': list(cfg.post_onset_s),
                          'baseline_s': list(cfg.baseline_s) if cfg.baseline_s else None, 'n_null': n_draw})
    dec.labels = ['pre - baseline', 'post onset - baseline', 'post orth. to pre']
    return dec


def coding_summary(dec: Optional[Decomposition]) -> Optional[dict]:
    if dec is None:
        return None
    x = dec.extras
    return {'angle_deg': float(x['angle_deg']), 'norm': np.asarray(x['norm']).tolist(),
            'split_half_r': np.asarray(x['split_half_r']).tolist(), 'p_null': np.asarray(x['p_null']).tolist(),
            'window_frames': x['window_frames'], 've_solo': np.asarray(dec.ve_solo).tolist()}
