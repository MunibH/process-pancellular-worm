"""Photon-pooled 2-D signal (stage B): sum the channels over z BEFORE taking the ratio.

Why: GFP is a few counts above background per 1.08 um voxel, so most in-mask voxels fail the
per-voxel noise test (``noisy``) and are dropped from ``dRR0``. Their photons are still real. A
ratio of sums (sum of GFP over a column / sum of RFP over the same voxels) weights every voxel by
its photon count, which is the optimal weighting for shot noise, and it keeps dim voxels that a
mean of per-voxel ratios must discard.

Pool set: tissue voxels with RFP expression that are not excluded for an *artifact* reason
(RFP unstable, too many flagged samples, saturated, registration noise, chronic bad plane).
Voxels excluded only as noisy / low SNR / incoherent / low baseline / low finite ARE pooled.

Per frame a column uses the voxels whose sample is present (not flagged) in both channels; both
sums are divided by the fraction of the column's reference RFP those voxels carry ("cover"), so a
dropped voxel does not look like an intensity dip, and the column is NaN when cover is too low.
The pooled traces then go through the same correction, gap fill, low-pass and baseline code as
single voxels. The same is done once more pooling over z and y, for the A-P profile.
"""
from __future__ import annotations

import numpy as np

from .baseline import r0_percentile, r0_window
from .correction import correct
from .params import EXCL
from .temporal import interpolate_gaps, lowpass
from .voxels import keep_components

ARTIFACT_BITS = (EXCL['outside_tissue'] | EXCL['low_expression'] | EXCL['rfp_unstable'] | EXCL['bad_samples']
                 | EXCL['saturated'] | EXCL['bad_zplane'] | EXCL['reg_noisy'])


def pool_mask(pre_reason: np.ndarray) -> np.ndarray:
    """(Z, H, W) bool: voxels whose photons may be pooled (no artifact bit in the pre-pass reasons)."""
    return (np.asarray(pre_reason) & ARTIFACT_BITS) == 0


class Accumulator:
    """Running z-sums for the pooled product; ``add`` one plane at a time."""

    def __init__(self, T: int, N: int):
        self.G = np.zeros((T, N), np.float32)        # sum of GFP over present voxels
        self.R = np.zeros((T, N), np.float32)        # sum of the denominator RFP
        self.Rraw = np.zeros((T, N), np.float32)     # sum of the raw (unsmoothed) RFP
        self.cover = np.zeros((T, N), np.float32)    # sum of reference RFP of present voxels
        self.total = np.zeros(N, np.float32)         # sum of reference RFP of all pool voxels
        self.n_vox = np.zeros(N, np.int32)           # pool voxels per column
        self.var_g = np.zeros(N, np.float32)         # sum of expected GFP variance (noise model)
        self.gref = np.zeros(N, np.float32)          # sum of reference GFP

    def add(self, G, R, R_den, rref, gref, sig_g, m):
        """One z-plane: G, R (T, N) with flagged samples NaN; R_den (T, N) or None; rref/gref/sig_g (N,);
        m (N,) bool pool mask of the plane."""
        den = R if R_den is None else R_den
        present = np.isfinite(G) & np.isfinite(R) & np.isfinite(den) & m[None]
        self.G += np.where(present, G, 0)
        self.R += np.where(present, den, 0)
        self.Rraw += np.where(present, R, 0)
        w = np.where(m, np.nan_to_num(rref), 0).astype(np.float32)
        self.cover += present * w[None]
        self.total += w
        self.n_vox += m
        self.var_g += np.where(m, np.nan_to_num(sig_g) ** 2, 0).astype(np.float32)
        self.gref += np.where(m, np.nan_to_num(gref), 0).astype(np.float32)

    def reduce(self, groups: np.ndarray, n_groups: int) -> 'Accumulator':
        """Sum columns into ``n_groups`` groups (``groups`` (N,) int, < 0 = leave out)."""
        T = self.G.shape[0]
        out = Accumulator(T, n_groups)
        keep = groups >= 0
        P = np.zeros((int(keep.sum()), n_groups), np.float32)
        P[np.arange(P.shape[0]), groups[keep]] = 1.0
        for k in ('G', 'R', 'Rraw', 'cover'):
            setattr(out, k, getattr(self, k)[:, keep] @ P)
        for k in ('total', 'var_g', 'gref'):
            setattr(out, k, getattr(self, k)[keep] @ P)
        out.n_vox = (self.n_vox[keep].astype(np.float32) @ P).astype(np.int32)
        return out


def pooled_signal(acc: Accumulator, frame_ok, fps: float, p, window, Z_patch, g_rfp, modes) -> dict:
    """Pooled sums -> dR/R0 traces.

    Args:
        acc: Accumulator over (T, N) columns.
        frame_ok: (T,) good frames.
        window: (start, stop) pre-encounter baseline window or None (percentile baseline).
        Z_patch: (T, N) registration quality per column or None; g_rfp (T,); modes (T, k) or None.

    Returns:
        dict: dRR0, dRR0_filtered (T, N) float32 (NaN outside ``valid``), valid (N,) bool, R0 (N,),
        noise (N,) measured per-sample noise (std of dRR0 - dRR0_filtered), expected_noise (N,),
        cover_t (T,) median cover over valid columns, finite_frac (N,).
    """
    T, N = acc.G.shape
    ok_rows = np.asarray(frame_ok, bool)
    with np.errstate(all='ignore'):
        cover = acc.cover / np.where(acc.total > 0, acc.total, np.nan)[None]
        use = cover >= p.pooled_min_cover
        G = np.where(use, acc.G / cover, np.nan).astype(np.float32)
        R = np.where(use, acc.Rraw / cover, np.nan).astype(np.float32)
        R_den = np.where(use, acc.R / cover, np.nan).astype(np.float32)
        G[~ok_rows] = np.nan
        R[~ok_rows] = np.nan
        R_den[~ok_rows] = np.nan
        rref = np.nanmedian(R, axis=0)
    mode = p.correction
    if mode in ('regress_local', 'regress_rfp_modes', 'gfp_nuisance') and (Z_patch is None or g_rfp is None):
        mode = 'regress'
    if mode in ('regress_rfp_modes', 'gfp_nuisance') and modes is None:
        mode = 'regress_local'
    Q, _, _ = correct(G, R, rref, mode, fps, p.regress_hp_hz, R_den=R_den, Z_patch=Z_patch, g_rfp=g_rfp, modes=modes)
    Qf, _ = interpolate_gaps(Q, int(round(p.max_fill_s * fps)))
    Q_lp = lowpass(Qf, fps, p.lowpass_hz, p.lowpass_order)
    if window is not None:
        R0 = r0_window(Q_lp, ok_rows, window, p.min_baseline_sample_frac)
    else:
        R0 = r0_percentile(Q_lp, ok_rows, p.baseline_percentile)
    with np.errstate(all='ignore'):
        R0s = np.where(R0 > 0, R0, np.nan)
        d = (Q / R0s - 1.0).astype(np.float32)
        df = (Q_lp / R0s - 1.0).astype(np.float32)
        noise = np.nanstd(d - df, axis=0).astype(np.float32)
        fin = np.isfinite(d[ok_rows]).mean(0) if ok_rows.any() else np.zeros(N)
        exp_noise = (np.sqrt(acc.var_g) / np.where(acc.gref > 0, acc.gref, np.nan)).astype(np.float32)
    valid = ((acc.n_vox >= p.pooled_min_voxels) & (acc.total > 0) & np.isfinite(R0s)
             & (fin >= p.min_finite_frac) & (exp_noise <= p.max_rel_noise))
    d[:, ~valid] = np.nan
    df[:, ~valid] = np.nan
    with np.errstate(all='ignore'):
        cover_t = np.nanmedian(cover[:, valid], axis=1) if valid.any() else np.full(T, np.nan)
    return {'dRR0': d, 'dRR0_filtered': df, 'valid': valid, 'R0': np.asarray(R0, np.float32), 'noise': noise,
            'expected_noise': exp_noise, 'cover_t': cover_t.astype(np.float32), 'finite_frac': fin.astype(np.float32)}


def run_pooled(acc: Accumulator, shape_hw, frame_ok, fps: float, p, window, zncc_patch_t, nearest, g_rfp, modes) -> dict:
    """The 2-D pooled product and the pooled A-P profile.

    Args:
        acc: Accumulator filled over all planes ((T, Hb*Wb) columns).
        shape_hw: (Hb, Wb).
        zncc_patch_t: (T, nP) z-mean patch ZNCC or None; nearest: (Hb*Wb,) nearest patch per column.

    Returns:
        dict of arrays named as written to preprocessed.zarr (``pooled_*``).
    """
    Hb, Wb = shape_hw
    T = acc.G.shape[0]
    Zp = None if zncc_patch_t is None else np.asarray(zncc_patch_t, np.float32)[:, nearest]
    r2 = pooled_signal(acc, frame_ok, fps, p, window, Zp, g_rfp, modes)
    valid2 = r2['valid'].reshape(Hb, Wb)
    if p.min_component_voxels > 1:                       # despeckle (2-D components)
        valid2 = keep_components(valid2, False, max(2, int(p.min_component_voxels) // 4))
    v = valid2.reshape(-1)
    for k in ('dRR0', 'dRR0_filtered'):
        r2[k][:, ~v] = np.nan

    # A-P profile: pool the valid columns of each x over y as well
    groups = np.where(v, np.tile(np.arange(Wb), Hb), -1)
    acc_x = acc.reduce(groups, Wb)
    Zx = None
    if Zp is not None:
        with np.errstate(all='ignore'):
            Zx = np.stack([np.nanmean(Zp[:, np.flatnonzero(groups == x)], axis=1) if (groups == x).any()
                           else np.full(T, np.nan, np.float32) for x in range(Wb)], axis=1).astype(np.float32)
    rx = pooled_signal(acc_x, frame_ok, fps, p, window, Zx, g_rfp, modes)
    ok_rows = np.asarray(frame_ok, bool)
    with np.errstate(all='ignore'):
        fin_x = np.isfinite(rx['dRR0_filtered'][ok_rows]).mean(0) if ok_rows.any() else np.zeros(Wb)
    ap_valid = rx['valid'] & (fin_x >= p.ap_min_finite_frac)
    return {
        'pooled_dRR0': r2['dRR0'].reshape(T, Hb, Wb), 'pooled_dRR0_filtered': r2['dRR0_filtered'].reshape(T, Hb, Wb),
        'pooled_valid': valid2, 'pooled_R0': r2['R0'].reshape(Hb, Wb), 'pooled_noise': r2['noise'].reshape(Hb, Wb),
        'pooled_expected_noise': r2['expected_noise'].reshape(Hb, Wb),
        'pooled_n_voxels': acc.n_vox.reshape(Hb, Wb).astype(np.int16),
        'pooled_cover_t': r2['cover_t'],
        'pooled_kymo_ap_t': rx['dRR0_filtered'], 'pooled_kymo_ap_raw_t': rx['dRR0'],
        'pooled_ap_valid': ap_valid, 'pooled_ap_noise': rx['noise'],
    }
