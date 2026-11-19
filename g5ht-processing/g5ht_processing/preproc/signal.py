"""Stage B (light, minutes): extract cache -> analysis-ready per-voxel dR/R0 + QC masks.

Order of operations (each per-z step runs in parallel threads):
  frames   ZNCC/intensity/missing/manual evidence -> frame_ok, bad_tz
  bleach   global exponential fits of RFP and GFP (applied per ``p.bleach``)
  B1       per-voxel RFP level, GFP level and noise -> global noise model var = a + b*F
  B2       per-sample RFP misregistration flags; optional 3-D smoothing of the flagged RFP
           (denominator); motion/expression correction -> Q (T, voxels); frames with too many
           invalid samples are dropped
  enc      encounter: manual > metadata > confident data-inferred suggestion
  B3       short-gap fill, zero-phase low-pass, baselines (pre-encounter + percentile, per voxel
           then regionally smoothed), dR/R0, local-coherence map
  voxels   validity mask: artifact reasons + informative-voxel criteria, with per-voxel reasons
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

import numpy as np

from . import annotations as ann
from . import context, io
from .baseline import baseline_window, r0_percentile, r0_window, smooth_r0
from .correction import correct, fit_bleach
from .encounter import infer_encounter
from .frames import flag_bad_tz, frame_flags, voxel_patches
from .access import null_region_mask
from .noise import diff_sigma, expected_sigma, fit_noise_model, rfp_sample_flags
from .posture import coupling_index, posture_signals, summary_of
from .temporal import highpass
from .params import BAD_SAMPLE, FRAME_BAD, PreprocParams
from .spatial import local_coherence, plane_median_floor, ring_kernel, sigma_vox, smooth_frames
from .temporal import interpolate_gaps, lowpass
from .voxels import build_valid, reason_counts
from . import pooled as pooled_mod

# arrays written to preprocessed.zarr: name -> chunking kind
OUTPUT_ARRAYS = {
    'ratio': '4d', 'dRR0': '4d', 'dRR0_filtered': '4d', 'bad_sample': '4d', 'filled': '4d',
    'zmip': 'thw',
    'valid_mask': 'zhw', 'exclude_reason': 'zhw', 'R0_pre': 'zhw', 'R0_pct': 'zhw',
    'R0_pre_voxel': 'zhw', 'R0_pct_voxel': 'zhw', 'coherence_map': 'zhw',
    'rfp_ref': 'zhw', 'gfp_ref': 'zhw', 'expected_noise': 'zhw', 'weight': 'zhw',
    'snr_map': 'zhw', 'noise_map': 'zhw', 'finite_frac': 'zhw', 'beta_motion': 'zhw',
    'rfp_excess': 'zhw', 'bad_sample_frac': 'zhw', 'patch_bad_frac': 'zhw', 'tissue_frac': 'zhw', 'sat_frac': 'zhw',
    'beta_zncc': 'zhw', 'beta_grfp': 'zhw', 'nuisance_var_frac': 'zhw', 'noise_total': 'zhw', 'null_mask': 'zhw',
    'rfp_mode_t': 'small', 'rfp_mode_loading': 'small', 'beta_modes': 'small',   # regress_rfp_modes only
    'rfp_ref_native': 'native', 'valid_mask_native': 'native',
    'bad_tz': 'small', 'zncc_tz': 'small', 'bad_z': 'small', 'frame_ok': 'small',
    'bad_reason_t': 'small', 't_s': 'small', 'bleach_rfp': 'small', 'bleach_gfp': 'small',
    'global_rfp': 'small', 'global_gfp': 'small', 'global_signal': 'small',
    'missing_frac_t': 'small', 'invalid_frac_t': 'small', 'coherence_null95': 'small',
    'zncc_patch_mean_t': 'small', 'null_region_t': 'small', 'kymo_ap_t': 'small',
    # schema 2.2: acquisition-volume grid, valid A-P extent, photon-pooled 2-D product (pooled.py)
    'volume_dropped': 'small', 'ap_valid': 'small',
    'pooled_dRR0': 'thw', 'pooled_dRR0_filtered': 'thw', 'pooled_valid': 'small', 'pooled_R0': 'small',
    'pooled_noise': 'small', 'pooled_expected_noise': 'small', 'pooled_n_voxels': 'small',
    'pooled_cover_t': 'small', 'pooled_kymo_ap_t': 'small', 'pooled_kymo_ap_raw_t': 'small',
    'pooled_ap_valid': 'small', 'pooled_ap_noise': 'small',
}


def _log(msg, verbose=True):
    if verbose:
        print(f'[signal {datetime.now():%H:%M:%S}] {msg}', flush=True)


def run_signal(out_dir: str, p: PreprocParams, n_jobs: int = 8, z_sel=None, write: bool = True,
               extract=None, behavior='auto', figures: bool | None = None, verbose: bool = True,
               posture='auto'):
    """Run stage B.

    Args:
        out_dir: dataset OUT_DIR.
        p: parameters.
        n_jobs: worker threads.
        z_sel: optional list of z positions (into the extract cache) -> quick preview on a subset.
        write: write preprocessed.zarr (+ QC). False returns the in-memory result only.
        extract: pre-opened extract cache (io.load_extract) to avoid reopening.
        behavior: BehaviorData, None, or 'auto' (load from <OUT_DIR>/nir if present).
        figures: override p.save_figures.
        posture: dict from posture.posture_signals, None, or 'auto' (read <OUT_DIR>/nir once; slow on a cold
            file system, so callers running stage B repeatedly should pass it in).

    Returns:
        SimpleNamespace with every array in OUTPUT_ARRAYS (Z-H-W layout) plus ``meta``.
    """
    t0 = time.time()
    p.validate()
    E = extract if extract is not None else io.load_extract(out_dir)
    if E is None:
        raise FileNotFoundError(f'no extract cache in {io.preprocess_dir(out_dir)}; run stage extract first')
    gA, rA = E.array('gfp'), E.array('rfp')
    T, Zall, Hb, Wb = gA.shape
    N = Hb * Wb
    zsel = list(range(Zall)) if z_sel is None else [int(z) for z in z_sel]
    Z = len(zsel)
    fps = float(p.fps or E.meta['fps'])
    t_s = np.asarray(E.t_s, float)
    voxel_um = tuple(E.meta.get('voxel_size_um_zyx') or (1.08, 1.08, 1.08))
    tissue_frac = E.tissue_frac[zsel]
    sat_frac = E.sat_frac[zsel]

    # ------------------------------------------------------------------ frames
    zncc = E.zncc_tz[:, zsel]
    bad_tz, bad_z = flag_bad_tz(zncc, p.zncc_mad_k, p.chronic_zncc_floor)
    with np.errstate(all='ignore'):
        global_rfp = np.nanmedian(E.rfp_med_tz[:, zsel], axis=1)
        global_gfp = np.nanmedian(E.gfp_med_tz[:, zsel], axis=1)
        missing_t = np.nanmean(E.missing_frac_tz[:, zsel], axis=1)
    manual = np.zeros(T, bool)
    manual[ann.manual_bad_frames(out_dir, T)] = True
    # volumes that never reached the registered zarr are NaN rows of the cache (row == acquisition volume)
    vol_dropped = np.asarray(E.volume_dropped, bool) if E.has('volume_dropped') else np.zeros(T, bool)
    missing_t = np.where(vol_dropped | ~np.isfinite(missing_t), 1.0, missing_t)
    frame_ok, reason_t = frame_flags(bad_tz, bad_z, global_rfp, missing_t, manual, p, fps, global_gfp=global_gfp)
    _log(f'frames: {int((~frame_ok).sum())}/{T} bad frames ({int(((reason_t & FRAME_BAD["startup"]) > 0).sum())} startup), '
         f'{int(bad_tz.sum())} bad (t,z), {int(bad_z.sum())} chronic bad planes', verbose)

    # local registration QC (patch ZNCC from stage A); same patch grid for every z
    b_hw = int(E.meta['extract_params']['bin_hw'])
    has_patches = E.has('zncc_patch_tz') and p.patch_zncc_floor is not None
    if E.has('zncc_patch_tz'):
        zncc_patch = np.asarray(E.zncc_patch_tz, np.float32)[:, zsel]          # (T, Z, nP)
        covering, nearest = voxel_patches(np.asarray(E.patch_bounds), np.asarray(E.patch_centers), Hb, Wb, b_hw)
        with np.errstate(all='ignore'):
            zncc_patch_mean_t = np.nanmean(zncc_patch, axis=(1, 2)).astype(np.float32)
    else:
        zncc_patch, covering, nearest = None, None, None
        zncc_patch_mean_t = np.full(T, np.nan, np.float32)
        if p.correction == 'regress_local':
            raise ValueError('regress_local needs zncc_patch_tz in the extract cache: re-run stage extract')

    # ------------------------------------------------------------------ bleaching
    curve_r, info_r = fit_bleach(t_s, global_rfp, frame_ok, p.bleach_min_tau_s)
    curve_g, info_g = fit_bleach(t_s, global_gfp, frame_ok, p.bleach_min_tau_s)
    corr_r, corr_g = p.bleach in ('rfp', 'both'), p.bleach in ('gfp', 'both')

    drop_t = ~frame_ok

    def load_z(j):
        z = zsel[j]
        G = np.asarray(gA[:, z], dtype=np.float32).reshape(T, N)
        R = np.asarray(rA[:, z], dtype=np.float32).reshape(T, N)
        drop = drop_t | bad_tz[:, j]
        G[drop] = np.nan
        R[drop] = np.nan
        if corr_g:
            G /= curve_g[:, None]
        if corr_r:
            R /= curve_r[:, None]
        return G, R

    pool = ThreadPoolExecutor(max_workers=max(1, n_jobs))

    # ------------------------------------------------------------------ B1: levels + noise
    def b1(j):
        G, R = load_z(j)
        with np.errstate(all='ignore'):
            rref = np.nanmedian(R, axis=0)
            gref = np.nanmedian(G, axis=0)
        return rref, gref, diff_sigma(R), diff_sigma(G)

    B1 = list(pool.map(b1, range(Z)))
    rref = np.stack([b[0] for b in B1])          # (Z, N)
    gref = np.stack([b[1] for b in B1])
    sigR = np.stack([b[2] for b in B1])
    sigG = np.stack([b[3] for b in B1])
    cand = (tissue_frac.reshape(Z, N) >= p.min_tissue_frac) & np.isfinite(rref) & (rref > 0)
    aR, bR, diagR = fit_noise_model(rref[cand], sigR[cand])
    aG, bG, diagG = fit_noise_model(gref[cand], sigG[cand])
    sigR_exp = expected_sigma(rref, aR, bR)
    sigG_exp = expected_sigma(gref, aG, bG)
    with np.errstate(all='ignore'):
        relG = np.where(gref > 0, sigG_exp / gref, np.inf)
        relR = np.where(rref > 0, sigR_exp / rref, np.inf)
        rel_noise = np.sqrt(relG ** 2 + relR ** 2) if p.correction == 'ratio' else relG
    _log(f'noise model: RFP var = {aR:.2f} + {bR:.3f}*F ; GFP var = {aG:.2f} + {bG:.3f}*F', verbose)

    # ------------------------------------------------------------------ B2: flags + correction
    # per-frame global RFP factor (bleach + whole-volume dips) so only LOCAL deviations get flagged
    with np.errstate(all='ignore'):
        gl = global_rfp / (curve_r if corr_r else 1.0)
        gfac = gl / np.nanmedian(gl[frame_ok]) if frame_ok.any() else np.ones(T)
    Q_all = np.full((T, Z, N), np.nan, np.float32)
    bad_s = np.zeros((T, Z, N), np.uint8)                 # BAD_SAMPLE bitfield
    smooth_den = p.denominator == 'smooth' and p.rfp_smooth_um > 0
    # pass 1: per-sample flags (and, for the smoothed denominator, the flagged RFP itself)
    R_all = np.full((T, Z, N), np.nan, np.float32) if smooth_den else None

    def patch_flags(j):
        """(T, N) bool: the voxel's image patch is poorly registered in that frame."""
        if not has_patches:
            return None
        zp = zncc_patch[:, j]                                            # (T, nP)
        with np.errstate(all='ignore'):
            med = np.nanmedian(zp, axis=0)
            # scale from the UPPER tail only (values above the median are the well-registered
            # frames), so a long misregistered stretch (worm001: the whole pre-encounter period at
            # the nose) cannot inflate the threshold that should catch it
            up = np.where(zp >= med[None], zp - med[None], np.nan)
            mad = 1.4826 * np.nanmedian(up, axis=0) + 1e-4
            thr = np.minimum(p.patch_zncc_floor, med - p.patch_zncc_mad_k * mad)
            badp = ~(zp >= thr[None])                                    # NaN patch -> bad
        out = np.zeros((T, N), bool)
        for slot in range(covering.shape[1]):
            k = covering[:, slot]
            ok = k >= 0
            if ok.any():
                out[:, ok] |= badp[:, k[ok]]
        return out

    def b2_flags(j):
        _, R = load_z(j)
        flags, excess = rfp_sample_flags(R, sigR_exp[j], fps, p.sample_z_k, p.rfp_slow_dev_max,
                                         p.rfp_slow_hz, gfac)
        n_fin = np.isfinite(R).sum(0)
        bsf = (flags > 0).sum(0) / np.maximum(n_fin, 1)
        pf = patch_flags(j)
        if pf is not None:
            flags[pf & np.isfinite(R)] |= BAD_SAMPLE['patch']
            pbf = (pf & np.isfinite(R)).sum(0) / np.maximum(n_fin, 1)
        else:
            pbf = np.zeros(N, np.float32)
        bad_s[:, j] = flags
        if R_all is not None:
            R[flags > 0] = np.nan
            with np.errstate(all='ignore'):
                R_all[:, j] = R / np.where(rref[j] > 0, rref[j], np.nan)[None]     # relative fluctuation
        return excess, bsf.astype(np.float32), pbf.astype(np.float32)

    B2a = list(pool.map(b2_flags, range(Z)))
    rfp_excess = np.stack([b[0] for b in B2a])
    bad_sample_frac = np.stack([b[1] for b in B2a])
    patch_bad_frac = np.stack([b[2] for b in B2a])

    # RFP temporal modes (regress_rfp_modes): the static channel's shared fast structure IS the
    # registration / defocus artifact. Gram matrix over candidate voxels accumulated per plane
    # (T x T), eigen-decomposed; computed on the UNsmoothed flagged relative RFP.
    g_rfp_cov = (global_rfp / (curve_r if corr_r else 1.0)).astype(np.float32)
    rfp_modes, mode_loading = None, None
    if p.correction in ('regress_rfp_modes', 'gfp_nuisance'):
        def b2_modes(j):
            if R_all is not None:
                Rr = R_all[:, j][:, cand[j]]
            else:
                _, R = load_z(j)
                R[bad_s[:, j] > 0] = np.nan
                with np.errstate(all='ignore'):
                    Rr = (R / np.where(rref[j] > 0, rref[j], np.nan)[None])[:, cand[j]]
            X = highpass(np.asarray(Rr, np.float32), fps, p.regress_hp_hz)
            okm = np.isfinite(X)
            X0 = np.where(okm, X, 0.0).astype(np.float32)
            okf = okm.astype(np.float32)
            return (X0 @ X0.T).astype(np.float64), (okf @ okf.T).astype(np.float64)
        Mg = np.zeros((T, T)); Cg = np.zeros((T, T))
        for Mj, Cj in pool.map(b2_modes, range(Z)):
            Mg += Mj
            Cg += Cj
        Mg = Mg / np.maximum(Cg, 1.0)
        good_t = np.diag(Cg) > 0
        Mg[~good_t] = 0.0
        Mg[:, ~good_t] = 0.0
        ev, EV = np.linalg.eigh(Mg)
        order = np.argsort(ev)[::-1][:int(p.rfp_modes_k)]
        modes = (EV[:, order] * np.sqrt(np.maximum(ev[order], 0))[None]).astype(np.float32)   # RMS relative-RFP units
        hg = highpass(g_rfp_cov.reshape(-1, 1), fps, p.regress_hp_hz)[:, 0]
        hgz = np.nan_to_num(hg)
        if (hgz ** 2).sum() > 0:                                        # orthogonalise against global RFP
            modes = modes - np.outer(hgz, (hgz @ np.nan_to_num(modes)) / (hgz ** 2).sum())
        modes[~good_t] = np.nan
        rfp_modes = modes
        _log(f'RFP modes: {modes.shape[1]} modes, eigenvalue fractions '
             f'{np.round(ev[order] / max(ev[ev > 0].sum(), 1e-12), 3).tolist()}', verbose)
    if R_all is not None:
        # RFP is static: smoothing the flagged per-sample RELATIVE RFP (R / R_ref) over its 3-D
        # neighbourhood removes its shot noise while keeping the frame-wise intensity/motion term;
        # multiplying the voxel's own level back (in b2) keeps every voxel's expression, so the
        # ratio gets no static spatial bias. Done after flagging so mis-registered samples never
        # leak into their neighbours.
        R_all = smooth_frames(R_all.reshape(T, Z, Hb, Wb), sigma_vox(p.rfp_smooth_um, voxel_um),
                              pool=pool).reshape(T, Z, N)

    # pass 2: correction
    def b2(j):
        G, R = load_z(j)
        flags = bad_s[:, j] > 0
        G[flags] = np.nan
        R[flags] = np.nan
        R_den = None if R_all is None else (R_all[:, j] * rref[j][None]).astype(np.float32)
        need_z = zncc_patch is not None and p.correction in ('regress_local', 'regress_rfp_modes', 'gfp_nuisance')
        Zp = zncc_patch[:, j][:, nearest].astype(np.float32) if need_z else None
        Q, beta, extra = correct(G, R, rref[j], p.correction, fps, p.regress_hp_hz, R_den=R_den,
                                 Z_patch=Zp, g_rfp=g_rfp_cov, modes=rfp_modes)
        Q_all[:, j] = Q
        core = cand[j]
        with np.errstate(all='ignore'):
            if core.sum() >= 5:
                qn = Q[:, core] / np.nanmedian(Q[:, core], axis=0)
                gq = np.nanmedian(qn, axis=1)
            else:
                gq = np.full(T, np.nan)
        return beta, gq, extra

    B2 = list(pool.map(b2, range(Z)))
    beta = np.stack([b[0] for b in B2])
    zero = np.zeros(N, np.float32)
    beta_zncc = np.stack([b[2].get('beta_zncc', zero) for b in B2])
    beta_grfp = np.stack([b[2].get('beta_grfp', zero) for b in B2])
    nuis_frac = np.stack([b[2].get('nuisance_var_frac', zero) for b in B2])
    beta_modes = None
    if rfp_modes is not None:
        k_m = rfp_modes.shape[1]
        beta_modes = np.stack([b[2].get('beta_modes', np.zeros((N, k_m), np.float32)) for b in B2])   # (Z, N, k)
        beta_modes = np.moveaxis(beta_modes, 2, 0).reshape(k_m, Z, Hb, Wb).astype(np.float32)        # (k, Z, H, W)
        mode_loading = beta_modes
    with np.errstate(all='ignore'):
        global_signal = np.nanmedian(np.stack([b[1] for b in B2], 1), axis=1)
    n_s = max(1, np.isfinite(Q_all).sum() + (bad_s > 0).sum())
    _log(f'per-sample flags: {100 * (bad_s > 0).sum() / n_s:.2f}% of samples '
         f'(RFP {100 * ((bad_s & 3) > 0).sum() / n_s:.2f}%, patch {100 * ((bad_s & 4) > 0).sum() / n_s:.2f}%); '
         f'correction={p.correction}, denominator={p.denominator}, bleach={p.bleach}', verbose)

    # frames with too many invalid candidate samples (next to bad runs, partial misregistration)
    cflat = cand.reshape(-1)
    with np.errstate(all='ignore'):
        invalid_t = 1.0 - np.isfinite(Q_all.reshape(T, -1)[:, cflat]).mean(1) if cflat.any() else np.zeros(T)
    newly_bad = frame_ok & (invalid_t > p.max_invalid_frac_t)
    if newly_bad.any():
        reason_t[newly_bad] |= FRAME_BAD['missing']
        frame_ok = reason_t == 0
        drop_t = ~frame_ok
        Q_all[newly_bad] = np.nan
        _log(f'frames: {int(newly_bad.sum())} more dropped (> {100 * p.max_invalid_frac_t:.0f}% invalid samples)',
             verbose)

    # ------------------------------------------------------------------ encounter + window
    if isinstance(behavior, str) and behavior == 'auto':
        behavior = context.load_behavior_safe(out_dir, verbose=verbose)
    sig = context.behavior_signals(behavior, T)
    sig['global_signal'] = global_signal
    if isinstance(posture, str) and posture == 'auto':
        posture = posture_signals(out_dir, T)
        _log('posture: ' + ('loaded from nir/ (angles, eigenworms, curvatures)' if posture else 'not available'), verbose)
    suggestion = infer_encounter(sig, fps, p)
    enc = ann.resolve_encounter(out_dir, suggestion, p.use_auto_encounter)
    for w in enc['warnings']:
        _log(f'WARNING: {w}', verbose)
    win = baseline_window(frame_ok, fps, enc['frame'], p) if p.baseline_source != 'percentile' else \
        {'window': None, 'guard_s': None, 'n_good': 0, 'reason': f'baseline_source=percentile ({p.dataset_kind})'}
    use_pre = win['window'] is not None
    _log(f"encounter: {enc['frame']} ({enc['source']}); suggestion {suggestion['frame']} "
         f"(confidence {suggestion['confidence']}); baseline: "
         f"{'pre-encounter ' + str(win['window']) if use_pre else 'percentile (' + win['reason'] + ')'}",
         verbose)

    # ------------------------------------------------------------------ B3: filtering + baselines
    dRR0 = np.full((T, Z, N), np.nan, np.float32)
    dRR0_f = np.full((T, Z, N), np.nan, np.float32)     # holds Q_lp between the two B3 passes
    filled = np.zeros((T, Z, N), bool)
    max_fill = int(round(p.max_fill_s * fps))
    ok_rows = frame_ok
    shp = (Z, Hb, Wb)
    # artifact-clean voxels (the only ones that may inform a neighbour's baseline): low-expression /
    # unstable voxels have finite but meaningless ratios
    with np.errstate(all='ignore'):
        fin_q = np.isfinite(Q_all[ok_rows]).mean(0).reshape(shp) if ok_rows.any() else np.zeros(shp)
    pre_maps = {'tissue_frac': tissue_frac, 'rfp_ref': rref.reshape(shp),
                'rel_noise': rel_noise.reshape(shp), 'rfp_excess': rfp_excess.reshape(shp),
                'bad_sample_frac': bad_sample_frac.reshape(shp), 'patch_bad_frac': patch_bad_frac.reshape(shp),
                'sat_frac': sat_frac, 'finite_frac': fin_q, 'nuisance_var_frac': nuis_frac.reshape(shp)}
    clean, pre_reason, _ = build_valid(pre_maps, bad_z, p)

    # ------------------------------------------------------------------ photon-pooled z-sums (pooled.py)
    pool_m = pooled_mod.pool_mask(pre_reason).reshape(Z, N) & cand
    acc = pooled_mod.Accumulator(T, N)

    def pooled_plane(j):
        G, R = load_z(j)
        flags = bad_s[:, j] > 0
        G[flags] = np.nan
        R[flags] = np.nan
        R_den = None if R_all is None else (R_all[:, j] * rref[j][None]).astype(np.float32)
        return j, G, R, R_den

    for j0 in range(0, Z, max(1, n_jobs)):                 # bounded memory: n_jobs planes at a time
        for j, G, R, R_den in pool.map(pooled_plane, range(j0, min(Z, j0 + max(1, n_jobs)))):
            acc.add(G, R, R_den, rref[j], gref[j], sigG_exp[j], pool_m[j])
    del R_all
    group = p.baseline_space == 'group'
    # frames that define each voxel's own level in the group baseline: 'pre' = the baseline window
    # (a voxel that responds more than its neighbourhood then keeps its full dR/R0), 'all' = every good frame
    lev_rows = ok_rows
    if use_pre and p.baseline_level_window == 'pre':
        lev_rows = ok_rows.copy()
        lev_rows[:win['window'][0]] = False
        lev_rows[win['window'][1]:] = False
    sig2d = sigma_vox(p.baseline_group_um, voxel_um)[1:] if group else None

    def b3_lp(j):
        Q = Q_all[:, j]
        Qf, fill = interpolate_gaps(Q, max_fill)
        Q_lp = lowpass(Qf, fps, p.lowpass_hz, p.lowpass_order)
        dRR0_f[:, j] = Q_lp
        filled[:, j] = fill
        r0p = r0_percentile(Q_lp, ok_rows, p.baseline_percentile)
        r0w = (r0_window(Q, ok_rows, win['window'], p.min_baseline_sample_frac) if use_pre
               else np.full(N, np.nan, np.float32))
        if not group:
            return r0p, r0w, r0p, r0w
        # group percentile: pool the DIMENSIONLESS low-passed ratio of clean voxels in-plane, take the
        # percentile of the pooled trace and scale by the voxel's own level. A low percentile of a noisy
        # per-voxel trace is biased low (~1.3 sigma; +45% on the GFP control); the pooled trace is not.
        cj = clean[j].reshape(N)
        with np.errstate(all='ignore'):
            lev = np.nanmedian(np.where(lev_rows[:, None], Q_lp, np.nan), axis=0)
            if lev_rows is not ok_rows:                    # too few window samples -> whole-recording level
                lev_all = np.nanmedian(np.where(ok_rows[:, None], Q_lp, np.nan), axis=0)
                few = np.isfinite(Q_lp[lev_rows]).sum(0) < max(3, p.min_baseline_sample_frac * lev_rows.sum())
                lev = np.where(few | ~np.isfinite(lev), lev_all, lev)
            rel = np.where(cj[None] & (lev > 0)[None], Q_lp / lev[None], np.nan).astype(np.float32)
        pooled = smooth_frames(rel.reshape(T, Hb, Wb), sig2d, pool=None).reshape(T, N)
        with np.errstate(all='ignore'):
            g_pct = r0_percentile(pooled, ok_rows, p.baseline_percentile) * lev
            g_win = (r0_window(pooled, ok_rows, win['window'], p.min_baseline_sample_frac) * lev if use_pre
                     else np.full(N, np.nan, np.float32))
        r0p_g = np.where(np.isfinite(g_pct), g_pct, r0p).astype(np.float32)
        r0w_g = np.where(np.isfinite(g_win), g_win, r0w).astype(np.float32) if use_pre else r0w
        return r0p_g, r0w_g, r0p, r0w

    B3a = list(pool.map(b3_lp, range(Z)))
    R0_pct_vox = np.stack([b[2] for b in B3a]).reshape(shp)
    R0_pre_vox = np.stack([b[3] for b in B3a]).reshape(shp)
    R0_pct_in = np.stack([b[0] for b in B3a]).reshape(shp)
    R0_pre_in = np.stack([b[1] for b in B3a]).reshape(shp)
    if p.baseline_space in ('local', 'group'):
        def regional(R0v):
            masked = np.where(clean & (R0v > 0), R0v, np.nan).astype(np.float32)
            sm = smooth_r0(masked, p.baseline_smooth_um, voxel_um)
            return np.where(np.isfinite(sm), sm, R0v).astype(np.float32)   # fallback: own value
        R0_pct = regional(R0_pct_in)
        R0_pre = regional(R0_pre_in) if use_pre else R0_pre_vox
    else:
        R0_pct, R0_pre = R0_pct_vox.copy(), R0_pre_vox.copy()
    R0 = (R0_pre if use_pre else R0_pct).reshape(Z, N)
    ring = ring_kernel(*p.coherence_ring)

    def b3(j):
        Q = Q_all[:, j]
        Q_lp = dRR0_f[:, j].copy()
        with np.errstate(all='ignore'):
            R0s = np.where(R0[j] > 0, R0[j], np.nan)
            d = Q / R0s - 1.0
            df = Q_lp / R0s - 1.0
            resid = d - df
            snr = np.nanvar(df, axis=0) / np.nanvar(resid, axis=0)
            noise = np.nanstd(resid, axis=0)
            fin = np.isfinite(d[ok_rows]).mean(0) if ok_rows.any() else np.zeros(N)
        coh, null95 = local_coherence(df[ok_rows].reshape(-1, Hb, Wb), ring, p.coherence_null_draws, seed=j)
        dRR0[:, j] = d
        dRR0_f[:, j] = df
        return snr.astype(np.float32), noise.astype(np.float32), fin.astype(np.float32), coh.reshape(N), null95

    B3 = list(pool.map(b3, range(Z)))
    pool.shutdown()
    snr = np.stack([b[0] for b in B3])
    noise_map = np.stack([b[1] for b in B3])
    finite_frac = np.stack([b[2] for b in B3])
    coherence = np.stack([b[3] for b in B3])
    coh_null95 = np.array([b[4] for b in B3], np.float32)
    R0 = R0.reshape(shp)

    # ------------------------------------------------------------------ voxel validity
    maps = {'tissue_frac': tissue_frac, 'rfp_ref': rref.reshape(shp),
            'rel_noise': rel_noise.reshape(shp), 'rfp_excess': rfp_excess.reshape(shp),
            'bad_sample_frac': bad_sample_frac.reshape(shp), 'patch_bad_frac': patch_bad_frac.reshape(shp),
            'sat_frac': sat_frac, 'nuisance_var_frac': nuis_frac.reshape(shp),
            'finite_frac': finite_frac.reshape(shp), 'r0_missing': ~(R0 > 0),
            'r0_low': plane_median_floor(R0, p.min_R0_frac) if p.min_R0_frac is not None else None,
            'coherence': coherence.reshape(shp), 'coherence_null95': coh_null95, 'snr': snr.reshape(shp)}
    valid, reason, vinfo = build_valid(maps, bad_z, p)
    inval = ~valid.reshape(Z * N)
    for arr in (Q_all, dRR0, dRR0_f):
        arr.reshape(T, Z * N)[:, inval] = np.nan
    # weights: the larger of the model noise (in the fitted band) and the measured in-band noise,
    # so motion noise the shot-noise model cannot know about (nose: 1.7x) lowers the weight
    nyq = fps / 2.0
    band = np.sqrt(p.lowpass_hz / max(nyq - p.lowpass_hz, 1e-6)) if p.lowpass_hz else 1.0
    with np.errstate(all='ignore'):
        meas_inband = noise_map * band
        noise_total = np.where(np.isfinite(meas_inband), np.maximum(rel_noise * band, meas_inband), rel_noise * band)
        w = 1.0 / np.square(noise_total)
        med_w = np.nanmedian(w.reshape(-1)[~inval]) if (~inval).any() else 1.0
        weight = np.where(valid.reshape(Z, N), w / med_w, 0).astype(np.float32)
    dRR0_f4 = dRR0_f.reshape(T, Z, Hb, Wb)
    with np.errstate(all='ignore'), _quiet():
        zmip = np.nanmax(dRR0_f4, axis=1).astype(np.float32)
        # A-P profile of the signal: MEAN over valid voxels per x column (a z-max is biased upward on noisy
        # data: the GFP control reads 0.2-1.2 by z-MIP but 0.0 by mean)
        vcol = valid.sum((0, 1))
        kymo_ap = np.full((T, Wb), np.nan, np.float32)
        for x in np.flatnonzero(vcol >= p.ap_min_voxels):
            kymo_ap[:, x] = np.nanmean(dRR0_f4[:, :, :, x][:, valid[:, :, x]], axis=1)
        # valid A-P extent: enough valid voxels in the column AND a value in most good frames
        fin_x = np.isfinite(kymo_ap[frame_ok]).mean(0) if frame_ok.any() else np.zeros(Wb)
        ap_valid = (vcol >= p.ap_min_voxels) & (fin_x >= p.ap_min_finite_frac)

    P2 = pooled_mod.run_pooled(acc, (Hb, Wb), frame_ok, fps, p, win['window'] if use_pre else None,
                               np.nanmean(zncc_patch, axis=1) if zncc_patch is not None else None, nearest,
                               g_rfp_cov, rfp_modes)
    del acc
    foot_t = (tissue_frac >= p.min_tissue_frac).any(0)
    cover = {
        'footprint_valid_frac': float(valid.any(0).sum() / max(foot_t.sum(), 1)),
        'pooled_footprint_valid_frac': float(P2['pooled_valid'].sum() / max(foot_t.sum(), 1)),
        'ap_valid_frac': float(ap_valid.sum() / max(foot_t.any(0).sum(), 1)),
        'pooled_ap_valid_frac': float(P2['pooled_ap_valid'].sum() / max(foot_t.any(0).sum(), 1)),
        'valid_per_plane': valid.sum((1, 2)).tolist(),
        'tissue_per_plane': (tissue_frac >= p.min_tissue_frac).sum((1, 2)).tolist(),
        'pooled_voxels': int(pool_m.sum()),
    }
    with np.errstate(all='ignore'), _quiet():
        cover['kymo_noise_median'] = float(np.nanmedian(np.nanstd(np.diff(kymo_ap[frame_ok][:, ap_valid], axis=0), axis=0)) / np.sqrt(2)) if ap_valid.any() else None
        pk = P2['pooled_kymo_ap_t'][frame_ok][:, P2['pooled_ap_valid']]
        cover['pooled_kymo_noise_median'] = float(np.nanmedian(np.nanstd(np.diff(pk, axis=0), axis=0)) / np.sqrt(2)) if pk.size else None

    # posture coupling of the A-P pattern (diagnostic; the GFP control gives the null level)
    posture_cpl = None
    if posture and 'posture_angles' in posture:
        try:
            posture_cpl = coupling_index(kymo_ap, posture['posture_angles'], fps, frame_ok, enc['frame'])
        except Exception as e:  # noqa: BLE001
            _log(f'posture coupling failed: {type(e).__name__}: {e}', verbose)

    # negative-control region (no 5-HT release sites): its trace is a QC gate, never a regressor
    null_mask, null_info = null_region_mask(out_dir, shp, b_hw, tissue_frac >= p.min_tissue_frac, p.null_roi, p.null_ref_roi)
    null_t = np.full(T, np.nan, np.float32)
    null_resid_t = np.full(T, np.nan, np.float32)
    scatter = {'reason': null_info.get('reason')}
    if null_mask is not None:
        sel = (valid & null_mask).reshape(Z * N)
        null_info['n_valid'] = int(sel.sum())
        if sel.sum() >= 10:
            wsel = weight.reshape(Z * N)[sel]
            with np.errstate(all='ignore'), _quiet():
                X = dRR0_f.reshape(T, Z * N)[:, sel]
                okx = np.isfinite(X)
                den_w = np.maximum((okx * wsel[None]).sum(1), 1e-12)
                null_t = (np.where(okx, X, 0) @ wsel) / den_w
                few = okx.sum(1) < 0.5 * sel.sum()
                null_t[few] = np.nan
                # the same weighted mean of the high-frequency residual: its std (x band factor) is
                # the trace's own noise floor, spatial noise correlations included
                Rr = dRR0.reshape(T, Z * N)[:, sel] - X
                okr = np.isfinite(Rr)
                null_resid_t = (np.where(okr, Rr, 0) @ wsel) / np.maximum((okr * wsel[None]).sum(1), 1e-12)
                null_resid_t[few] = np.nan
                null_flag_pre = float(((bad_s.reshape(T, Z * N)[:, sel] & BAD_SAMPLE['patch']) > 0)[
                    : (enc['frame'] or T)].mean()) if enc['frame'] else None
            null_t = null_t.astype(np.float32)
            null_info['patch_flag_frac_pre'] = null_flag_pre
            scatter = scatter_test(E, zsel, null_mask, valid, enc['frame'], frame_ok, b_hw, p)
    else:
        null_mask = np.zeros(shp, bool)

    # native-resolution views for overlays
    rfp_native = E.rfp_ref_native[zsel]
    b = int(E.meta['extract_params']['bin_hw'])
    vm_native = np.zeros(rfp_native.shape, bool)
    up = np.repeat(np.repeat(valid, b, axis=1), b, axis=2)
    vm_native[:, :up.shape[1], :up.shape[2]] = up

    counts = reason_counts(reason, maps['tissue_frac'] >= p.min_tissue_frac)
    n_tissue = int((tissue_frac >= p.min_tissue_frac).sum())
    meta = {
        **io.schema_attrs(), 'stage': 'signal', 'created_at': datetime.now().isoformat(timespec='seconds'),
        'git_rev': context.git_rev(), 'params': p.to_dict(), 'fps': fps,
        'shape_tzhw': [T, Z, Hb, Wb], 'z_index': [int(E.meta.get('z_index', list(range(Zall)))[z]) for z in zsel],
        'voxel_size_um_zyx': list(voxel_um), 'source_attrs': E.meta.get('source_attrs', {}),
        'frame_indices': E.meta.get('frame_indices'), 'extract_created_at': E.meta.get('created_at'),
        'encounter': {**{k: enc[k] for k in ('frame', 'source', 'confidence')},
                      'time_s': float(t_s[enc['frame']]) if enc['frame'] is not None and 0 <= enc['frame'] < T else None,
                      'warnings': enc['warnings']},
        'encounter_suggestion': suggestion,
        'baseline': {'source': 'pre_encounter' if use_pre else 'percentile', 'window': win['window'],
                     'guard_s': win['guard_s'], 'n_good_frames': win['n_good'], 'reason': win['reason'],
                     'percentile': p.baseline_percentile, 'space': p.baseline_space,
                     'smooth_um': p.baseline_smooth_um if p.baseline_space in ('local', 'group') else 0.0,
                     'group_um': p.baseline_group_um if p.baseline_space == 'group' else 0.0,
                     'baseline_source_param': p.baseline_source, 'dataset_kind': p.dataset_kind},
        'rfp_modes': None if rfp_modes is None else {'k': int(rfp_modes.shape[1])},
        'posture_coupling': summary_of(posture_cpl),
        'coherence': {'ring': list(p.coherence_ring), 'null95_per_z': [float(x) for x in coh_null95],
                      'floor': p.min_coherence},
        'null_region': {**null_info, 'noise_floor': _null_floor(null_t, null_resid_t, band, valid, null_mask, frame_ok, enc['frame'], zncc_patch_mean_t if has_patches else np.nanmean(zncc, 1))},
        'scatter_test': scatter,
        'patches': {'n': int(zncc_patch.shape[2]) if zncc_patch is not None else 0, 'floor': p.patch_zncc_floor},
        'noise_model': {'rfp': [aR, bR], 'gfp': [aG, bG]},
        'bleach_fit': {'rfp': info_r, 'gfp': info_g, 'applied': p.bleach},
        'mask': {'gmm_threshold': vinfo['gmm_threshold'], 'rfp_excess_threshold': vinfo['rfp_excess_threshold'],
                 'n_tissue_voxels': n_tissue, 'n_valid_voxels': int(valid.sum()),
                 # 3-D fraction: the anatomical mask is a 2-D outline through every z-plane, so most of this
                 # "tissue" is dim out-of-focus volume; see 'coverage' for the 2-D footprint / A-P numbers
                 'pct_valid_of_tissue': 100.0 * valid.sum() / max(n_tissue, 1), 'excluded_by_reason': counts},
        'coverage': cover,
        'frames': {'n_bad': int((~frame_ok).sum()), 'n_manual': int(manual.sum()),
                   'n_bad_tz': int(bad_tz.sum()), 'bad_z': np.flatnonzero(bad_z).tolist(),
                   'n_invalid_frac': int(newly_bad.sum()), 'n_volumes_dropped': int(vol_dropped.sum())},
        'runtime_s': round(time.time() - t0, 1),
        'diag': {'noise_rfp': diagR, 'noise_gfp': diagG, 'gmm': vinfo['gmm_diag']},
    }

    res = SimpleNamespace(
        ratio=Q_all.reshape(T, Z, Hb, Wb), dRR0=dRR0.reshape(T, Z, Hb, Wb), dRR0_filtered=dRR0_f4,
        bad_sample=bad_s.reshape(T, Z, Hb, Wb), filled=filled.reshape(T, Z, Hb, Wb), zmip=zmip,
        valid_mask=valid, exclude_reason=reason, R0_pre=R0_pre, R0_pct=R0_pct,
        R0_pre_voxel=R0_pre_vox, R0_pct_voxel=R0_pct_vox, coherence_map=coherence.reshape(shp),
        coherence_null95=coh_null95, invalid_frac_t=invalid_t.astype(np.float32),
        rfp_ref=rref.reshape(shp), gfp_ref=gref.reshape(shp),
        expected_noise=rel_noise.reshape(shp).astype(np.float32), weight=weight.reshape(shp),
        snr_map=snr.reshape(shp), noise_map=noise_map.reshape(shp), finite_frac=finite_frac.reshape(shp),
        beta_motion=beta.reshape(shp), rfp_excess=rfp_excess.reshape(shp),
        bad_sample_frac=bad_sample_frac.reshape(shp), patch_bad_frac=patch_bad_frac.reshape(shp),
        beta_zncc=beta_zncc.reshape(shp), beta_grfp=beta_grfp.reshape(shp), nuisance_var_frac=nuis_frac.reshape(shp),
        noise_total=noise_total.reshape(shp).astype(np.float32), null_mask=null_mask, null_region_t=null_t,
        zncc_patch_mean_t=zncc_patch_mean_t, kymo_ap_t=kymo_ap, tissue_frac=tissue_frac, sat_frac=sat_frac,
        rfp_ref_native=rfp_native, valid_mask_native=vm_native,
        bad_tz=bad_tz, zncc_tz=zncc, bad_z=bad_z, frame_ok=frame_ok, bad_reason_t=reason_t, t_s=t_s,
        bleach_rfp=curve_r, bleach_gfp=curve_g, global_rfp=global_rfp, global_gfp=global_gfp,
        global_signal=global_signal, missing_frac_t=missing_t,
        meta=meta, fps=fps, encounter_frame=enc['frame'], out_dir=out_dir,
        cfg=SimpleNamespace(fps=fps), behavior=behavior, enc_signals=sig, posture=posture,
        rfp_mode_t=rfp_modes, rfp_mode_loading=mode_loading, beta_modes=beta_modes,
        volume_dropped=vol_dropped, ap_valid=ap_valid, **P2,
    )
    for k, v in (posture or {}).items():
        setattr(res, f'beh_{k}', np.asarray(v, np.float32))
    _log(f"valid voxels: {meta['mask']['n_valid_voxels']} "
         f"({meta['mask']['pct_valid_of_tissue']:.1f}% of tissue); {meta['runtime_s']}s", verbose)
    if write:
        write_output(res, out_dir, verbose=verbose)
        if p.save_figures if figures is None else figures:
            from . import qc
            qc.make_report(res, out_dir, behavior=behavior)
    return res


def _null_floor(null_t, null_resid_t, band, valid, null_mask, frame_ok, enc_frame, zncc_t) -> dict:
    """Pre/post std of the null-region trace vs its noise floor, and its correlation with
    registration quality. Floor = std of the same weighted mean applied to the high-frequency
    residual (dRR0 - dRR0_filtered), converted to the fitted band: it carries the real spatial
    noise correlations, unlike an independent-voxel sum."""
    out = {'std_pre': None, 'floor_pre': None, 'r_zncc_pre': None, 'std_post': None, 'floor_post': None,
           'r_zncc_post': None, 'n_voxels': int((valid & null_mask).sum())}
    if not np.isfinite(null_t).any():
        return out
    from .temporal import nan_corr
    T = len(null_t)
    rows_pre = frame_ok & (np.arange(T) < (enc_frame if enc_frame is not None else T))
    rows_post = frame_ok & ~rows_pre
    for key, rows in (('pre', rows_pre), ('post', rows_post)):
        x = np.where(rows, null_t, np.nan)
        r = np.where(rows, null_resid_t, np.nan)
        if np.isfinite(x).sum() >= 10:
            out[f'std_{key}'] = float(np.nanstd(x))
            out[f'floor_{key}'] = float(np.nanstd(r) * band) if np.isfinite(r).sum() >= 10 else None
            out[f'r_zncc_{key}'] = nan_corr(x, np.asarray(zncc_t, float))
    return out


def scatter_test(E, zsel, null_mask, valid, enc_frame, frame_ok, b_hw, p) -> dict:
    """Is the post-encounter rise inside the null region optical spread from the pharynx?
    Compare the (post - pre) change of raw GFP in the background annulus next to the null region
    (stage-A A-P background profile, bg_gfp_txw) with the change inside the null region."""
    out = {'reason': 'ok'}
    if enc_frame is None or not E.has('bg_gfp_txw'):
        out['reason'] = 'no encounter' if enc_frame is None else 'no A-P background profile (bg_mode global)'
        return out
    T = len(frame_ok)
    pre = frame_ok & (np.arange(T) < enc_frame)
    post = frame_ok & (np.arange(T) >= enc_frame)
    if pre.sum() < 5 or post.sum() < 5:
        out['reason'] = 'too few frames'
        return out
    sel = valid & null_mask
    zs_with = np.flatnonzero(sel.any((1, 2)))
    if zs_with.size == 0:
        out['reason'] = 'empty null region'
        return out
    xs = np.flatnonzero(sel.any((0, 1)))
    cols = np.unique((xs * b_hw + b_hw / 2) // p.bg_column_px).astype(int)
    bg = np.asarray(E.bg_gfp_txw)[:, zsel]                                     # (T, Z, nX)
    cols = cols[cols < bg.shape[2]]
    with np.errstate(all='ignore'):
        ann_d = float(np.nanmean(bg[post][:, zs_with][:, :, cols]) - np.nanmean(bg[pre][:, zs_with][:, :, cols]))
        gA = E.array('gfp')
        d_in = []
        for j in zs_with:
            Gz = np.asarray(gA[:, zsel[j]], np.float32)
            m = sel[j]
            d_in.append(np.nanmean(Gz[post][:, m]) - np.nanmean(Gz[pre][:, m]))
        in_d = float(np.nanmean(d_in))
    out.update({'annulus_dGFP': ann_d, 'null_region_dGFP': in_d,
                'ratio_annulus_over_tissue': float(ann_d / in_d) if in_d not in (0.0,) and np.isfinite(in_d) else None,
                'columns': cols.tolist(), 'z_planes': [int(zsel[j]) for j in zs_with]})
    return out


def attach_enc_signals(pp, behavior):
    """Give a loaded Preprocessed the behavior/global signals used for encounter figures."""
    T = len(pp.t_s)
    sig = context.behavior_signals(behavior, T)
    sig['global_signal'] = pp.global_signal
    pp.enc_signals = sig
    pp.behavior = behavior
    return pp


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def write_output(res, out_dir: str, verbose: bool = True) -> str:
    """Write a stage-B result to <OUT_DIR>/preprocess/preprocessed.zarr (atomic replace)."""
    path = io.output_path(out_dir)
    grp = io.new_group(path)
    T, Z, Hb, Wb = res.dRR0_filtered.shape
    for name, kind in OUTPUT_ARRAYS.items():
        data = getattr(res, name, None)
        if data is None:
            continue
        data = np.asarray(data)
        if kind == '4d':
            chunks = (T, 1, Hb, Wb)
        elif kind == 'thw':
            chunks = (min(T, 256), Hb, Wb)
        elif kind == 'native':
            chunks = (1,) + data.shape[1:]
        else:
            chunks = data.shape
        io.put(grp, name, data, chunks=chunks)
    # small per-frame traces so downstream analyses never need to reopen NIR h5 / 4-D masks
    T = res.dRR0_filtered.shape[0]
    io.put(grp, 'bad_sample_frac_t', (res.bad_sample[:, res.valid_mask] > 0).mean(1).astype(np.float32))
    # beh_pumping (Hz), beh_speed (mm/s), beh_velocity (signed mm/s, > 0 forward) and beh_reversal (fraction of
    # NIR frames in a reversal bout) on the volume clock, from the NIR locomotion (schema 2.1)
    beh = context.behavior_signals(res.behavior, T) if getattr(res, 'behavior', None) is not None else {}
    for k, v in beh.items():
        if v is not None:
            io.put(grp, f'beh_{k}', np.asarray(v, np.float32))
    for k, v in (getattr(res, 'posture', None) or {}).items():                 # posture per volume (A1)
        io.put(grp, f'beh_{k}', np.asarray(v, np.float32))
    io.set_attrs(grp, res.meta)
    io.commit(path)
    io.write_json(os.path.join(io.qc_dir(out_dir), 'encounter_suggestion.json'),
                  res.meta['encounter_suggestion'])
    _log(f'wrote {path}', verbose)
    return path


def voxel_variants(E, pp, z: int, y: int, x: int, p: PreprocParams,
                   modes=('ratio', 'ratio_static', 'regress', 'regress_local', 'regress_rfp_modes', 'gfp_nuisance'), lowpass_hz=None) -> dict:
    """Recompute one voxel's signal under several correction modes (for the Studio app).

    Uses the stored frame flags/baseline window of ``pp`` and the extract cache ``E``; z is a
    position in the output (mapped through ``pp.meta['z_index']`` to the cache).

    Returns:
        {'gfp', 'rfp': (T,) bg-subtracted channels, '<mode>': (T,) dR/R0 low-passed, ...}
    """
    zi = list(E.meta.get('z_index', [])).index(pp.meta['z_index'][z]) if E.meta.get('z_index') else z
    T = E.array('gfp').shape[0]
    G = np.asarray(E.array('gfp')[:, zi, y, x], np.float32).reshape(T, 1)
    R = np.asarray(E.array('rfp')[:, zi, y, x], np.float32).reshape(T, 1)
    out = {'gfp': G[:, 0].copy(), 'rfp': R[:, 0].copy()}
    drop = ~np.asarray(pp.frame_ok, bool) | np.asarray(pp.bad_tz)[:, z] | (np.asarray(pp.bad_sample)[:, z, y, x] > 0)
    G[drop] = np.nan
    R[drop] = np.nan
    fps = pp.fps
    cut = p.lowpass_hz if lowpass_hz is None else lowpass_hz
    win = (pp.meta.get('baseline') or {}).get('window')
    with np.errstate(all='ignore'):
        rref = np.array([np.nanmedian(R)], np.float32)
    Zp = None
    if E.has('zncc_patch_tz'):
        Hb, Wb = pp.valid_mask.shape[1:]
        _, nearest = voxel_patches(np.asarray(E.patch_bounds), np.asarray(E.patch_centers), Hb, Wb,
                                   int(pp.meta['params']['bin_hw']))
        Zp = np.asarray(E.zncc_patch_tz[:, zi, nearest[y * Wb + x]], np.float32).reshape(T, 1)
    rm = np.asarray(pp.rfp_mode_t, np.float32) if pp.has('rfp_mode_t') else None
    for mode in modes:
        if mode in ('regress_local', 'regress_rfp_modes', 'gfp_nuisance') and Zp is None:
            continue
        if mode in ('regress_rfp_modes', 'gfp_nuisance') and rm is None:
            continue
        Q, _, _ = correct(G, R, rref, mode, fps, p.regress_hp_hz, Z_patch=Zp, g_rfp=np.asarray(pp.global_rfp, np.float32),
                          modes=rm)
        Qf, _ = interpolate_gaps(Q, int(round(p.max_fill_s * fps)))
        Q_lp = lowpass(Qf, fps, cut, p.lowpass_order)
        ok = np.asarray(pp.frame_ok, bool)
        R0 = (r0_window(Q, ok, win, 0.3) if win else r0_percentile(Q_lp, ok, p.baseline_percentile))
        with np.errstate(all='ignore'):
            out[mode] = (Q_lp[:, 0] / R0[0] - 1.0).astype(np.float32)
    return out
