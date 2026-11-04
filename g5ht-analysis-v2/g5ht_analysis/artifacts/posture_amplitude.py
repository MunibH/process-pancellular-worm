"""Amplitude-aware posture-coupling tests: does a sensor worm carry posture-locked signal beyond what GFP
control worms (no sensor) produce through registration and optics?

The posture coupling index (``posture.coupling_index``) is a correlation and therefore blind to amplitude. The
tests here work in *fractional* units (log of the level, so a 2x raised sensor level does not inflate a
multiplicative artifact) and compare amplitudes:

1. **Posture-event-triggered averages (PTA)**: events defined identically in every worm (head-bend onsets from
   posture PC1 zero crossings, head-curvature peaks, movement onsets, reversal onsets); the event-triggered change
   of the log level per voxel, per normalised A-P bin and per ROI, with bootstrap confidence intervals over events.
   The two controls give the artifact envelope.
2. **Conserved-mass test**: a displacement moves fluorescence, it does not create it. Fluorescence integrated over
   an ROI dilated by more than the displacement (``dilate_xy`` voxels in-plane, ``dilate_z`` planes) is immune to
   in-plane and z displacement to first order; defocus and biology remain, and defocus is bounded by the same
   integral of the RFP channel. Compared with the per-voxel mean of the undilated core (artifact-prone).
3. **Control-calibrated artifact model**: per voxel, the posture-locked amplitude of the GFP log level is modelled on
   the controls from what the RFP channel sees at that voxel (its own posture-locked amplitude and total
   fluctuation), the local relative gradients of both reference images and the local registration jitter. Applied
   to the sensor, measured minus predicted is the *excess* posture-locked amplitude; the controls' residuals give
   its null spread. Written to ``<preprocess>/qc/posture_excess.npz`` for dimred (step 4).
4. **Verdict per dimred component**: ``g5ht_analysis.dimred.posture_verdict`` reads the excess file and labels every
   posture-coupled component as candidate biology / consistent with artifact / undetermined.

    uv run --no-sync python -m g5ht_analysis.artifacts.posture_amplitude --nd2 <worm.nd2> [--out cache.npz]
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np

from g5ht_processing.preproc import io
from g5ht_processing.preproc.frames import voxel_patches
from g5ht_processing.preproc.temporal import highpass, lowpass, nan_corr

EVENT_CLASSES = ('bend_pos', 'bend_neg', 'headbend_peak', 'move_onset', 'reversal')
N_AP_BINS = 20          # normalised anterior-posterior bins (fraction of the tissue extent)
LOG_FLOOR = 0.05        # log(1 + dR/R0) floor (dR/R0 = -0.95)


# ----------------------------------------------------------------------------- events
def _onsets(mask: np.ndarray, min_pre: int, min_len: int) -> np.ndarray:
    """Frames where ``mask`` turns True after >= min_pre False frames and stays True >= min_len frames."""
    m = np.asarray(mask, bool)
    out = []
    i = 0
    T = len(m)
    while i < T:
        if m[i] and (i == 0 or not m[i - 1]):
            j = i
            while j < T and m[j]:
                j += 1
            pre = i - (np.flatnonzero(m[:i])[-1] + 1 if m[:i].any() else 0)
            if (j - i) >= min_len and pre >= min_pre:
                out.append(i)
            i = j
        else:
            i += 1
    return np.asarray(out, int)


def _separate(frames: np.ndarray, min_sep: int) -> np.ndarray:
    keep = []
    last = -10 ** 9
    for f in sorted(frames):
        if f - last >= min_sep:
            keep.append(f)
            last = f
    return np.asarray(keep, int)


def event_frames(pp, min_sep_s: float = 4.0) -> dict:
    """{class: frames}. Same definitions for every worm; only good frames are used as event frames."""
    fps = pp.fps
    ok = np.asarray(pp.frame_ok, bool)
    T = len(ok)
    sep = int(round(min_sep_s * fps))
    ev = {}

    def prep(x, hp=True):
        x = np.where(ok, np.asarray(x, np.float32), np.nan)
        x = lowpass(x, fps, 0.3, 4)
        return highpass(x, fps, 1 / 60.0) if hp else x

    if pp.has('beh_posture_pc'):
        pc1 = prep(np.asarray(pp.beh_posture_pc, float)[:T, 0])
        s = np.nanstd(pc1)
        sign = np.sign(np.nan_to_num(pc1))
        cross = np.flatnonzero((sign[1:] != sign[:-1]) & (sign[1:] != 0) & (sign[:-1] != 0)) + 1
        pos, neg = [], []
        look = int(round(5 * fps))
        for c in cross:
            seg = pc1[c:c + look]
            if not np.isfinite(seg).any():
                continue
            ext = np.nanmax(np.abs(seg))
            if ext >= 0.7 * s and ok[c]:
                (pos if sign[c] > 0 else neg).append(c)
        ev['bend_pos'] = _separate(np.asarray(pos, int), sep)
        ev['bend_neg'] = _separate(np.asarray(neg, int), sep)
    if pp.has('beh_posture_head_curv'):
        hc = np.abs(prep(np.asarray(pp.beh_posture_head_curv, float)[:T], hp=False))
        thr = np.nanmean(hc) + np.nanstd(hc)
        peaks = [i for i in range(1, T - 1) if np.isfinite(hc[i]) and hc[i] > thr and hc[i] >= hc[i - 1] and hc[i] >= hc[i + 1] and ok[i]]
        ev['headbend_peak'] = _separate(np.asarray(peaks, int), sep)
    if pp.has('beh_speed'):
        sp = prep(np.asarray(pp.beh_speed, float)[:T], hp=False)
        moving = np.nan_to_num(sp) > 0.01
        ev['move_onset'] = _separate(_onsets(moving, int(round(3 * fps)), int(round(2 * fps))), sep)
    if pp.has('beh_velocity'):
        v = prep(np.asarray(pp.beh_velocity, float)[:T], hp=False)
        rev = np.nan_to_num(v) < -0.003
        ev['reversal'] = _separate(_onsets(rev, int(round(1.5 * fps)), int(round(1.5 * fps))), sep)
    return {k: v for k, v in ev.items() if v.size}


# ----------------------------------------------------------------------------- ROIs
def tissue_mask(pp) -> np.ndarray:
    return np.asarray(pp.tissue_frac, float) > 0.5


def ap_bands(pp, n: int = 8) -> tuple:
    """(labels (Z, H, W) int, -1 outside tissue; edges in x) equal-length bands of the tissue's x extent."""
    t = tissue_mask(pp)
    xs = np.flatnonzero(t.any((0, 1)))
    lo, hi = int(xs[0]), int(xs[-1]) + 1
    edges = np.linspace(lo, hi, n + 1).astype(int)
    lab = np.full(t.shape, -1, np.int16)
    x = np.arange(t.shape[2])
    for b in range(n):
        sel = (x >= edges[b]) & (x < edges[b + 1])
        lab[:, :, sel] = np.where(t[:, :, sel], b, -1)
    return lab, edges


def ap_norm(pp) -> np.ndarray:
    """(W,) normalised A-P coordinate of every x column (0 = anterior tissue edge, 1 = posterior)."""
    t = tissue_mask(pp)
    xs = np.flatnonzero(t.any((0, 1)))
    lo, hi = float(xs[0]), float(xs[-1])
    return (np.arange(t.shape[2]) - lo) / max(hi - lo, 1.0)


def rois_for(out_dir: str, pp, n_bands: int = 8) -> dict:
    """{name: (Z, H, W) bool}: A-P bands (every worm) + hand-drawn ROIs and the null region when present."""
    from g5ht_processing.preproc.access import roi_masks
    lab, _ = ap_bands(pp, n_bands)
    rois = {f'band_{b}': lab == b for b in range(n_bands)}
    shape = lab.shape
    m, _, _ = roi_masks(out_dir, shape, int(pp.meta['params'].get('bin_hw', 3)))
    rois.update({k: np.asarray(v, bool) for k, v in m.items()})
    if pp.has('null_mask') and np.asarray(pp.null_mask).any():
        rois['null_region'] = np.asarray(pp.null_mask, bool)
    return rois


def dilate(mask: np.ndarray, xy: int = 4, z: int = 2) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    zz, yy, xx = np.mgrid[-z:z + 1, -xy:xy + 1, -xy:xy + 1]
    se = ((zz / max(z, 1)) ** 2 + (yy / max(xy, 1)) ** 2 + (xx / max(xy, 1)) ** 2) <= 1.0
    return binary_dilation(np.asarray(mask, bool), structure=se)


# ----------------------------------------------------------------------------- per-voxel posture amplitude
def _blocks(n: int, fps: float, block_s: float = 15.0) -> np.ndarray:
    return (np.arange(n) // max(4, int(round(block_s * fps)))) % 2


def _ridge_pred(Xc, Yz, blk, lam):
    pred = np.zeros_like(Xc)
    k = Yz.shape[1]
    for fold in (0, 1):
        tr, te = blk != fold, blk == fold
        if tr.sum() < 10 or te.sum() < 5:
            continue
        G = Yz[tr].T @ Yz[tr] + lam * tr.sum() * np.eye(k)
        B = np.linalg.solve(G, Yz[tr].T @ Xc[tr])
        pred[te] = Yz[te] @ B
    return pred


def ridge_amplitude(X: np.ndarray, Yz: np.ndarray, blk: np.ndarray, lam: float = 1e-2, min_finite: float = 0.8,
                    n_null: int = 0, seed: int = 0):
    """Held-out ridge of every column of X (n, N) on the standardised regressors Yz (n, k), alternating blocks.
    Returns (posture-predicted std, total std, held-out R^2[, null std]) per column; NaN where fewer than
    ``min_finite`` finite. ``n_null`` > 0 adds the RMS posture-predicted std obtained with the regressors circularly
    shifted (the chance level, which grows with the column's own variance): the null-corrected amplitude is
    sqrt(max(p^2 - null^2, 0))."""
    fin = np.isfinite(X)
    frac = fin.mean(0)
    with np.errstate(all='ignore'):
        mu = np.nanmean(X, 0)
    Xc = np.where(fin, X - mu[None], 0.0).astype(np.float32)
    pred = _ridge_pred(Xc, Yz, blk, lam)
    n = np.maximum(fin.sum(0) - 1, 1)
    with np.errstate(all='ignore'):
        p_std = np.sqrt((np.where(fin, pred, 0) ** 2).sum(0) / n)
        t_std = np.sqrt((np.where(fin, Xc, 0) ** 2).sum(0) / n)
        r_std = np.sqrt((np.where(fin, Xc - pred, 0) ** 2).sum(0) / n)
        r2 = 1 - r_std ** 2 / np.maximum(t_std ** 2, 1e-12)
    out = [p_std, t_std, r2]
    if n_null > 0:
        rng = np.random.default_rng(seed)
        T = len(Yz)
        acc = np.zeros(X.shape[1])
        for _ in range(n_null):
            sh = int(rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4)))
            pn = _ridge_pred(Xc, np.roll(Yz, sh, axis=0), blk, lam)
            with np.errstate(all='ignore'):
                acc += (np.where(fin, pn, 0) ** 2).sum(0) / n
        out.append(np.sqrt(acc / n_null))
    bad = frac < min_finite
    for a in out:
        a[bad] = np.nan
    return tuple(out)


def null_corrected(p: np.ndarray, null: np.ndarray, floor: float = 0.1) -> np.ndarray:
    """sqrt(max(p^2 - null^2, floor^2 * null^2)): what posture explains beyond chance."""
    with np.errstate(all='ignore'):
        return np.sqrt(np.maximum(p ** 2 - null ** 2, (floor * null) ** 2))


def posture_regressors(pp, n_pc: int = 4) -> np.ndarray:
    """(T, n_pc + 2) high-passed, standardised posture PCs + head / body curvature (NaN on bad frames)."""
    T = len(np.asarray(pp.frame_ok))
    cols = []
    if pp.has('beh_posture_pc'):
        pc = np.asarray(pp.beh_posture_pc, float)[:T, :n_pc]
        cols += [pc[:, i] for i in range(pc.shape[1])]
    for k in ('beh_posture_head_curv', 'beh_posture_body_curv'):
        if pp.has(k):
            cols.append(np.asarray(getattr(pp, k), float)[:T])
    Y = np.stack(cols, 1).astype(np.float32)
    Y = np.where(np.asarray(pp.frame_ok, bool)[:, None], Y, np.nan)
    Y = highpass(Y, pp.fps, 1 / 60.0)
    with np.errstate(all='ignore'):
        Y = (Y - np.nanmean(Y, 0)) / np.maximum(np.nanstd(Y, 0), 1e-9)
    return Y


# ----------------------------------------------------------------------------- the per-plane pass
def _gradient_map(ref: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """|grad log F| of a smoothed reference image (per voxel, voxel^-1)."""
    from scipy.ndimage import gaussian_filter
    f = np.asarray(ref, float)
    fl = np.where(np.isfinite(f) & (f > 0), f, np.nan)
    floor = np.nanpercentile(fl[valid], 5) if valid.any() else 1.0
    sm = gaussian_filter(np.nan_to_num(np.log(np.clip(f, floor, None))), sigma=(0.5, 1.0, 1.0))
    g = np.gradient(sm)
    return np.sqrt(sum(x ** 2 for x in g)).astype(np.float32)


def run(out_dir: str, window_s=(-10.0, 15.0), base_s=(-10.0, -2.0), resp_s=(0.0, 10.0), dilate_xy: int = 4,
        dilate_z: int = 2, n_bands: int = 8, verbose: bool = True) -> dict:
    """One pass over the planes: per-voxel posture amplitudes (GFP log level and RFP log level), PTA responses per
    voxel / normalised A-P bin / ROI, integrated (conserved-mass) ROI traces, gradient and jitter maps."""
    pp = io.load_preprocessed(out_dir)
    E = io.load_extract(out_dir)
    T, Z, H, W = pp.shape
    fps = pp.fps
    ok = np.asarray(pp.frame_ok, bool)
    valid = np.asarray(pp.valid_mask, bool)
    ev = event_frames(pp)
    classes = [c for c in EVENT_CLASSES if c in ev]
    rois = rois_for(out_dir, pp, n_bands)
    roi_names = list(rois)
    dil = {k: dilate(v, dilate_xy, dilate_z) for k, v in rois.items()}
    Y = posture_regressors(pp)
    rows = ok & np.isfinite(Y).all(1)
    Yz = Y[rows]
    blk = _blocks(int(rows.sum()), fps)
    apn = ap_norm(pp)
    ap_bin = np.clip((apn * N_AP_BINS).astype(int), 0, N_AP_BINS - 1)          # (W,)
    off = np.arange(int(round(window_s[0] * fps)), int(round(window_s[1] * fps)) + 1)
    b_sel = (off >= int(round(base_s[0] * fps))) & (off < int(round(base_s[1] * fps)))
    r_sel = (off >= int(round(resp_s[0] * fps))) & (off < int(round(resp_s[1] * fps)))
    n_off = len(off)
    rfp_ref = np.asarray(pp.rfp_ref, np.float32)
    gfp_ref = np.asarray(pp.gfp_ref, np.float32)
    gradG = _gradient_map(gfp_ref, valid)
    gradR = _gradient_map(rfp_ref, valid)
    _, nearest = voxel_patches(np.asarray(E.patch_bounds), np.asarray(E.patch_centers), H, W, int(pp.meta['params'].get('bin_hw', 3)))
    zp_all = np.asarray(E.zncc_patch_tz, np.float32)                              # (T, Z, nP)

    A_G = np.full((Z, H, W), np.nan, np.float32); S_G = A_G.copy(); R2_G = A_G.copy(); N_G = A_G.copy()
    A_R = A_G.copy(); S_R = A_G.copy(); N_R = A_G.copy()
    jitter = A_G.copy()
    pta_vox = {c: np.zeros((Z, H, W), np.float32) for c in classes}             # mean response (resp window - baseline)
    pta_vox_n = {c: np.zeros((Z, H, W), np.int32) for c in classes}
    pta_vox_sq = {c: np.zeros((Z, H, W), np.float32) for c in classes}
    ev_bin_sum = {c: np.zeros((len(ev[c]), n_off, N_AP_BINS)) for c in classes}
    ev_bin_cnt = {c: np.zeros((len(ev[c]), n_off, N_AP_BINS)) for c in classes}
    ev_roi_sum = {c: np.zeros((len(ev[c]), n_off, len(roi_names))) for c in classes}
    ev_roi_cnt = {c: np.zeros((len(ev[c]), n_off, len(roi_names))) for c in classes}
    ev_roiR_sum = {c: np.zeros((len(ev[c]), n_off, len(roi_names))) for c in classes}
    int_G = np.zeros((T, len(roi_names))); int_R = np.zeros((T, len(roi_names)))
    int_nG = np.zeros((T, len(roi_names))); int_nR = np.zeros((T, len(roi_names))); int_N = np.zeros(len(roi_names))
    bin_cnt_total = np.zeros(N_AP_BINS)

    def windows(L, frames):
        """(n_ev, n_off, N) baseline-subtracted log-level windows (NaN outside the recording)."""
        n = L.shape[1]
        out = np.full((len(frames), n_off, n), np.nan, np.float32)
        for k, e in enumerate(frames):
            idx = e + off
            inside = (idx >= 0) & (idx < T)
            w = np.full((n_off, n), np.nan, np.float32)
            w[inside] = L[idx[inside]]
            with np.errstate(all='ignore'):
                base = np.nanmean(w[b_sel], 0)
            out[k] = w - base[None]
        return out

    for z in range(Z):
        v = valid[z].ravel()
        if v.sum() < 5:
            continue
        D = np.asarray(pp.array('dRR0_filtered')[:, z], np.float32).reshape(T, -1)
        with np.errstate(all='ignore'):
            L = np.log(np.clip(1.0 + D, LOG_FLOOR, None))
        L[~ok] = np.nan
        L[:, ~v] = np.nan
        G = np.asarray(E.array('gfp')[:, z], np.float32).reshape(T, -1)
        R = np.asarray(E.array('rfp')[:, z], np.float32).reshape(T, -1)
        with np.errstate(all='ignore'):
            LR = np.log(np.clip(R / rfp_ref[z].ravel()[None], LOG_FLOOR, None))
        LR[~ok] = np.nan
        LR[:, ~v] = np.nan
        # per-voxel posture amplitudes (held-out ridge on the posture regressors)
        Lh = highpass(L[rows], fps, 1 / 60.0)
        LRh = highpass(LR[rows], fps, 1 / 60.0)
        a, s, r2, a0 = ridge_amplitude(Lh, Yz, blk, n_null=4)
        A_G[z] = a.reshape(H, W); S_G[z] = s.reshape(H, W); R2_G[z] = r2.reshape(H, W); N_G[z] = a0.reshape(H, W)
        a, s, _, a0 = ridge_amplitude(LRh, Yz, blk, n_null=4)
        A_R[z] = a.reshape(H, W); S_R[z] = s.reshape(H, W); N_R[z] = a0.reshape(H, W)
        zp = zp_all[:, z][:, nearest]                                          # (T, N)
        zh = highpass(np.where(ok[:, None], zp, np.nan), fps, 1 / 60.0)
        with np.errstate(all='ignore'):
            jitter[z] = np.nanstd(zh, 0).reshape(H, W)
        # PTA
        for c in classes:
            Wn = windows(L, ev[c])                                             # (n_ev, n_off, N)
            with np.errstate(all='ignore'):
                resp = np.nanmean(Wn[:, r_sel], 1)                             # (n_ev, N) response per event
            fin = np.isfinite(resp)
            pta_vox[c][z] += np.where(fin, resp, 0).sum(0).reshape(H, W)
            pta_vox_sq[c][z] += np.where(fin, resp ** 2, 0).sum(0).reshape(H, W)
            pta_vox_n[c][z] += fin.sum(0).reshape(H, W)
            finW = np.isfinite(Wn)
            W0 = np.where(finW, Wn, 0)
            # A-P bins: sum over valid voxels of each x column -> normalised bin
            col = np.tile(ap_bin, H)                                           # (N,) bin of every voxel
            for b in range(N_AP_BINS):
                sel = (col == b) & v
                if sel.any():
                    ev_bin_sum[c][:, :, b] += W0[:, :, sel].sum(2)
                    ev_bin_cnt[c][:, :, b] += finW[:, :, sel].sum(2)
            WnR = windows(LR, ev[c]); finR = np.isfinite(WnR); WR0 = np.where(finR, WnR, 0)
            for j, nm in enumerate(roi_names):
                sel = rois[nm][z].ravel() & v
                if sel.any():
                    ev_roi_sum[c][:, :, j] += W0[:, :, sel].sum(2)
                    ev_roi_cnt[c][:, :, j] += finW[:, :, sel].sum(2)
                    ev_roiR_sum[c][:, :, j] += WR0[:, :, sel].sum(2)
        for b in range(N_AP_BINS):
            bin_cnt_total[b] += ((np.tile(ap_bin, H) == b) & v).sum()
        # conserved-mass integrals over the dilated ROIs (raw background-subtracted channels, every voxel)
        for j, nm in enumerate(roi_names):
            m = dil[nm][z].ravel()
            if m.any():
                int_G[:, j] += np.nan_to_num(G[:, m]).sum(1); int_nG[:, j] += np.isfinite(G[:, m]).sum(1)
                int_R[:, j] += np.nan_to_num(R[:, m]).sum(1); int_nR[:, j] += np.isfinite(R[:, m]).sum(1)
                int_N[j] += m.sum()
        if verbose:
            print(f'  plane {z + 1}/{Z}', end='\r')
    with np.errstate(all='ignore'):
        for c in classes:
            n = np.maximum(pta_vox_n[c], 1)
            mean = pta_vox[c] / n
            var = pta_vox_sq[c] / n - mean ** 2
            pta_vox_sq[c] = np.where(pta_vox_n[c] >= 5, mean / np.sqrt(np.maximum(var, 1e-12) / n), np.nan).astype(np.float32)   # t-stat
            pta_vox[c] = np.where(pta_vox_n[c] >= 5, mean, np.nan).astype(np.float32)
        ev_bin = {c: np.where(ev_bin_cnt[c] >= 3, ev_bin_sum[c] / np.maximum(ev_bin_cnt[c], 1), np.nan) for c in classes}
        ev_roi = {c: np.where(ev_roi_cnt[c] >= 3, ev_roi_sum[c] / np.maximum(ev_roi_cnt[c], 1), np.nan) for c in classes}
        ev_roiR = {c: np.where(ev_roi_cnt[c] >= 3, ev_roiR_sum[c] / np.maximum(ev_roi_cnt[c], 1), np.nan) for c in classes}
        n_eff = np.maximum(np.nanmax(np.where(ok[:, None], int_nG, 0), 0), 1)          # voxels the extract actually has
        good = (int_nG >= 0.95 * n_eff[None]) & (int_nR >= 0.95 * n_eff[None]) & ok[:, None]
        int_logG = np.where(good, np.log(np.clip(int_G, 1e-6, None)), np.nan)
        int_logR = np.where(good, np.log(np.clip(int_R, 1e-6, None)), np.nan)
    out = {'T': T, 'fps': fps, 'classes': classes, 'events': {c: ev[c] for c in classes}, 'off': off, 'resp_sel': r_sel,
           'roi_names': roi_names, 'roi_nvox': {nm: int((rois[nm] & valid).sum()) for nm in roi_names},
           'ap_norm': apn, 'ap_bin': ap_bin, 'bin_nvox': bin_cnt_total,
           'A_G': A_G, 'S_G': S_G, 'R2_G': R2_G, 'A_R': A_R, 'S_R': S_R, 'N_G': N_G, 'N_R': N_R,
           'A_Gc': null_corrected(A_G, N_G), 'A_Rc': null_corrected(A_R, N_R),
           'jitter': jitter, 'gradG': gradG, 'gradR': gradR,
           'pta_vox': pta_vox, 'pta_vox_t': pta_vox_sq, 'pta_vox_n': pta_vox_n,
           'ev_bin': ev_bin, 'ev_roi': ev_roi, 'ev_roi_rfp': ev_roiR,
           'int_logG': int_logG, 'int_logR': int_logR, 'frame_ok': ok, 'valid': valid,
           'params': {'window_s': window_s, 'base_s': base_s, 'resp_s': resp_s, 'dilate_xy': dilate_xy, 'dilate_z': dilate_z}}
    if verbose:
        print(f'\n[posture_amplitude] {os.path.basename(out_dir)}: events ' + ', '.join(f'{c}: {len(ev[c])}' for c in classes))
    return out


# ----------------------------------------------------------------------------- summaries
def pta_amplitude(res: dict, cls: str, which: str = 'bin') -> dict:
    """Event-triggered response amplitude (mean over the response window minus baseline, log units) per
    normalised A-P bin (``which='bin'``) or per ROI (``'roi'`` GFP signal core, ``'roi_rfp'`` RFP core):
    mean over events, 95 % bootstrap CI, n events."""
    key = {'bin': 'ev_bin', 'roi': 'ev_roi', 'roi_rfp': 'ev_roi_rfp'}[which]
    W = res[key][cls]                                                          # (n_ev, n_off, K)
    with np.errstate(all='ignore'):
        resp = np.nanmean(W[:, res['resp_sel']], 1)                            # (n_ev, K)
    n_ev = resp.shape[0]
    rng = np.random.default_rng(0)
    with np.errstate(all='ignore'):
        mean = np.nanmean(resp, 0)
        boots = np.stack([np.nanmean(resp[rng.integers(0, n_ev, n_ev)], 0) for _ in range(500)]) if n_ev >= 3 else np.full((1, resp.shape[1]), np.nan)
    return {'mean': mean, 'lo': np.nanpercentile(boots, 2.5, 0), 'hi': np.nanpercentile(boots, 97.5, 0),
            'abs_mean': np.abs(mean), 'n_events': n_ev, 'per_event': resp}


def integrated_pta(res: dict, cls: str, which: str = 'ratio') -> dict:
    """Conserved-mass version: event-triggered change of the integrated log fluorescence over the dilated ROIs
    (``'G'``, ``'R'`` or ``'ratio'`` = log G - log R), same windows and bootstrap as ``pta_amplitude``."""
    x = {'G': res['int_logG'], 'R': res['int_logR'], 'ratio': res['int_logG'] - res['int_logR']}[which]   # (T, n_roi)
    off, r_sel = res['off'], res['resp_sel']
    b_sel = (off >= int(round(res['params']['base_s'][0] * res['fps']))) & (off < int(round(res['params']['base_s'][1] * res['fps'])))
    T = res['T']
    resp = []
    for e in res['events'][cls]:
        idx = e + off
        inside = (idx >= 0) & (idx < T)
        w = np.full((len(off), x.shape[1]), np.nan)
        w[inside] = x[idx[inside]]
        with np.errstate(all='ignore'):
            resp.append(np.nanmean(w[r_sel], 0) - np.nanmean(w[b_sel], 0))
    resp = np.asarray(resp)
    n_ev = len(resp)
    rng = np.random.default_rng(0)
    with np.errstate(all='ignore'):
        mean = np.nanmean(resp, 0)
        boots = np.stack([np.nanmean(resp[rng.integers(0, n_ev, n_ev)], 0) for _ in range(500)]) if n_ev >= 3 else np.full((1, x.shape[1]), np.nan)
    return {'mean': mean, 'lo': np.nanpercentile(boots, 2.5, 0), 'hi': np.nanpercentile(boots, 97.5, 0), 'abs_mean': np.abs(mean),
            'n_events': n_ev, 'per_event': resp}


def integrated_ridge(res: dict, pp, which: str = 'ratio') -> np.ndarray:
    """Held-out posture-predicted std of the integrated log traces (per ROI), posture PCs + curvature regressors."""
    x = {'G': res['int_logG'], 'R': res['int_logR'], 'ratio': res['int_logG'] - res['int_logR']}[which]
    Y = posture_regressors(pp)
    rows = res['frame_ok'] & np.isfinite(Y).all(1)
    Xh = highpass(np.where(rows[:, None], x, np.nan).astype(np.float32), res['fps'], 1 / 60.0)[rows]
    a, s, r2, a0 = ridge_amplitude(Xh, Y[rows], _blocks(int(rows.sum()), res['fps']), n_null=10)
    return null_corrected(a, a0), s, r2


# ----------------------------------------------------------------------------- control-calibrated artifact model
def voxel_features(res: dict) -> dict:
    """Per valid voxel with finite amplitudes: target log A_G and regressors (all log except jitter)."""
    AG, AR = res.get('A_Gc', res['A_G']), res.get('A_Rc', res['A_R'])          # null-corrected amplitudes
    v = res['valid'] & np.isfinite(AG) & np.isfinite(AR) & (AG > 0) & (AR > 0)
    with np.errstate(all='ignore'):
        X = np.stack([np.log(AR[v]), np.log(res['S_R'][v]), np.log(np.maximum(res['gradG'][v], 1e-4)),
                      np.log(np.maximum(res['gradR'][v], 1e-4)), np.log(np.maximum(res['jitter'][v], 1e-4))], 1)
        y = np.log(AG[v])
    return {'X': X.astype(np.float64), 'y': y.astype(np.float64), 'mask': v,
            'names': ['log A_RFP (null-corr.)', 'log S_RFP', 'log |grad log G|', 'log |grad log R|', 'log ZNCC jitter']}


def fit_artifact_model(controls: list, lam: float = 1e-3) -> dict:
    """Ridge regression of log A_G on the features, pooled over the control worms (each worm weighted equally).
    Returns coefficients, the pooled residual std (the null spread of the excess) and leave-one-worm-out R^2."""
    feats = [voxel_features(r) for r in controls]
    def fit(fs):
        X = np.concatenate([f['X'] for f in fs]); y = np.concatenate([f['y'] for f in fs])
        w = np.concatenate([np.full(len(f['y']), 1.0 / len(f['y'])) for f in fs]); w *= len(w) / w.sum()
        Xa = np.column_stack([np.ones(len(X)), X])
        G = (Xa * w[:, None]).T @ Xa + lam * len(X) * np.eye(Xa.shape[1])
        return np.linalg.solve(G, (Xa * w[:, None]).T @ y)
    beta = fit(feats)
    resid = [f['y'] - (np.column_stack([np.ones(len(f['X'])), f['X']]) @ beta) for f in feats]
    loo = []
    for i in range(len(feats)):
        if len(feats) < 2:
            break
        b = fit([f for j, f in enumerate(feats) if j != i])
        pred = np.column_stack([np.ones(len(feats[i]['X'])), feats[i]['X']]) @ b
        loo.append(1 - np.var(feats[i]['y'] - pred) / np.var(feats[i]['y']))
    return {'beta': beta, 'names': ['intercept'] + feats[0]['names'], 'resid_std': float(np.std(np.concatenate(resid))),
            'resid_std_per_worm': [float(np.std(r)) for r in resid], 'r2_in_sample': [float(1 - np.var(r) / np.var(f['y'])) for r, f in zip(resid, feats)],
            'r2_leave_one_worm_out': loo, 'n_voxels': [len(f['y']) for f in feats]}


def excess_map(res: dict, model: dict) -> dict:
    """measured log A_G minus the control-predicted value, per voxel, and in units of the control residual std."""
    f = voxel_features(res)
    pred = np.column_stack([np.ones(len(f['X'])), f['X']]) @ model['beta']
    ex = np.full(res['A_G'].shape, np.nan, np.float32)   # on the null-corrected A_G
    ex[f['mask']] = f['y'] - pred
    pm = np.full(res['A_G'].shape, np.nan, np.float32)
    pm[f['mask']] = np.exp(pred)
    z = ex / model['resid_std']
    return {'excess': ex, 'z': z.astype(np.float32), 'predicted_A_G': pm}


def excess_summary(ex: np.ndarray, rois: dict, valid: np.ndarray) -> dict:
    out = {}
    for nm, m in rois.items():
        sel = m & valid & np.isfinite(ex)
        if sel.sum() >= 20:
            x = ex[sel]
            out[nm] = {'n': int(sel.sum()), 'mean': float(x.mean()), 'median': float(np.median(x)),
                       'frac_positive': float((x > 0).mean()), 'p90': float(np.percentile(x, 90))}
    return out


def write_excess(out_dir: str, ex: dict, model: dict, pta_excess_ap: Optional[np.ndarray] = None, ap_norm_: Optional[np.ndarray] = None,
                 controls: Optional[list] = None) -> str:
    """``<preprocess>/qc/posture_excess.npz`` for dimred's posture verdict."""
    path = os.path.join(io.qc_dir(out_dir), 'posture_excess.npz')
    np.savez_compressed(path, excess=ex['excess'], z=ex['z'], beta=model['beta'], names=np.asarray(model['names']),
                        resid_std=model['resid_std'], pta_excess_ap=pta_excess_ap if pta_excess_ap is not None else np.array([]),
                        ap_norm=ap_norm_ if ap_norm_ is not None else np.array([]), controls=np.asarray(controls or []))
    return path


def load_excess(out_dir: str) -> Optional[dict]:
    path = os.path.join(io.preprocess_dir(out_dir), 'qc', 'posture_excess.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


# ----------------------------------------------------------------------------- cache + CLI
def cache_path(out_dir: str) -> str:
    return os.path.join(io.qc_dir(out_dir), 'posture_amplitude.npz')


def run_cached(out_dir: str, force: bool = False, **kw) -> dict:
    p = cache_path(out_dir)
    if os.path.exists(p) and not force:
        d = np.load(p, allow_pickle=True)
        return d['res'].item()
    res = run(out_dir, **kw)
    np.savez(p, res=np.array(res, dtype=object))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nd2', required=True, nargs='+')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    for nd2 in a.nd2:
        od = io.out_dir_from(nd2)
        res = run_cached(od, force=a.force)
        print(f'[posture_amplitude] {od}: cached -> {cache_path(od)}; events ' + ', '.join(f'{c}: {len(res["events"][c])}' for c in res['classes']))


if __name__ == '__main__':
    main()
