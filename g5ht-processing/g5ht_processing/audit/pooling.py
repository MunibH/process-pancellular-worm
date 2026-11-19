"""Weighted photon pooling: collapse a preprocessed recording to 2-D / A-P with a per-voxel weight.

``Q = sum_i w_i G_i / sum_i w_i R_i`` over the pool voxels of each (x, y) column, then the same
correction, gap fill, low-pass and baseline as ``preproc/pooled.py`` (whose ``Accumulator`` and
``run_pooled`` are reused unchanged). ``w = 1`` reproduces the pipeline's pooled product exactly.

Weighting schemes (``voxel_weights``):

    uniform     w = 1
    snr         w = g / (a + b g)     matched filter for the noise model var(G) = a + b G: dim voxels count less
    cut2        w = 1 if sqrt(a + b g) / g <= 2 else 0
    valid_only  w = 1 on voxels that are valid per voxel

Everything is rebuilt from ``preprocess/extract.zarr`` and ``preprocess/preprocessed.zarr``; nothing
in the pipeline outputs is modified. Used by the audit (step "projection") and by
``experiments/pooled_weighting``. Tested 2026-11-12 on 43 recordings: ``snr`` is about 10 % quieter
than ``uniform`` with the same coverage; pooled amplitudes are lower than the per-voxel mean because
dim voxels respond less.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..preproc import io
from ..preproc import pooled as pooled_mod
from ..preproc.frames import voxel_patches
from ..preproc.params import PreprocParams
from ..preproc.spatial import sigma_vox, smooth_frames

SCHEMES = ('uniform', 'snr', 'cut2', 'valid_only')


def voxel_weights(scheme: str, gref, var_g, valid) -> np.ndarray:
    """(Z, N) float32 weight of every voxel for one scheme.

    Args:
        gref: (Z, N) reference GFP level (median over good samples, counts above background).
        var_g: (Z, N) expected per-sample GFP variance from the noise model, a + b * gref.
        valid: (Z, N) bool per-voxel validity of the pipeline.
    """
    g = np.clip(np.nan_to_num(gref), 0, None)
    if scheme == 'uniform':
        return np.ones(g.shape, np.float32)
    if scheme == 'snr':
        w = g / np.maximum(var_g, 1e-9)
        return (w / max(float(np.nanmax(w)), 1e-12)).astype(np.float32)
    if scheme == 'cut2':
        with np.errstate(all='ignore'):
            return (np.sqrt(var_g) / np.where(g > 0, g, np.nan) <= 2.0).astype(np.float32)
    if scheme == 'valid_only':
        return np.asarray(valid, np.float32)
    raise ValueError(f'unknown scheme {scheme!r}')


def pooled_variants(out_dir: str, schemes=SCHEMES, n_jobs: int = 8, verbose: bool = True, configs=None) -> dict:
    """Recompute the pooled product of one preprocessed recording under several weighting schemes.

    Args:
        schemes: weighting schemes to run with the recording's own parameters (output name = scheme name).
        configs: optional list of ``(name, scheme, parameter overrides)`` for more outputs, e.g.
            ``('cover30', 'uniform', {'pooled_min_cover': 0.3})``; replaces ``schemes`` when given.

    Returns:
        {'schemes': {name: dict of ``pooled_*`` arrays as from pooled.run_pooled}, 'pp': Preprocessed,
         'weights_summary': {name: fraction of pool voxels with weight > 0, effective voxel count ratio}}
    """
    configs = list(configs) if configs is not None else [(s, s, {}) for s in schemes]
    schemes = tuple(dict.fromkeys(c[1] for c in configs))
    t0 = time.time()
    out_dir = io.out_dir_from(out_dir)
    E = io.load_extract(out_dir)
    pp = io.load_preprocessed(out_dir)
    p = PreprocParams.from_dict(pp.meta['params'])
    gA, rA = E.array('gfp'), E.array('rfp')
    T, _, Hb, Wb = gA.shape
    N = Hb * Wb
    ez = list(E.meta.get('z_index') or range(gA.shape[1]))
    zsel = [ez.index(z) for z in pp.meta['z_index']]                 # cache planes used by stage B
    Z = len(zsel)
    fps = pp.fps
    voxel_um = tuple(pp.meta['voxel_size_um_zyx'])
    frame_ok = np.asarray(pp.frame_ok, bool)
    bad_tz = np.asarray(pp.bad_tz, bool)
    bad_s = np.asarray(pp.bad_sample).reshape(T, Z, N) > 0
    rref = np.asarray(pp.rfp_ref, np.float32).reshape(Z, N)
    gref = np.asarray(pp.gfp_ref, np.float32).reshape(Z, N)
    aG, bG = pp.meta['noise_model']['gfp']
    var_g = np.maximum(aG + bG * np.clip(np.nan_to_num(gref), 0, None), 1e-12).astype(np.float32)
    sig_g = np.sqrt(var_g)
    valid = np.asarray(pp.valid_mask, bool).reshape(Z, N)
    cand = (np.asarray(pp.tissue_frac).reshape(Z, N) >= p.min_tissue_frac) & np.isfinite(rref) & (rref > 0)
    pool_m = pooled_mod.pool_mask(np.asarray(pp.exclude_reason)).reshape(Z, N) & cand
    corr_r, corr_g = p.bleach in ('rfp', 'both'), p.bleach in ('gfp', 'both')
    curve_r, curve_g = np.asarray(pp.bleach_rfp, np.float32), np.asarray(pp.bleach_gfp, np.float32)
    pool = ThreadPoolExecutor(max_workers=max(1, n_jobs))

    def load_z(j):
        """As stage B: bad frames / (t, z) and flagged samples are NaN."""
        G = np.asarray(gA[:, zsel[j]], np.float32).reshape(T, N)
        R = np.asarray(rA[:, zsel[j]], np.float32).reshape(T, N)
        drop = ~frame_ok | bad_tz[:, j]
        G[drop] = np.nan
        R[drop] = np.nan
        if corr_g:
            G /= curve_g[:, None]
        if corr_r:
            R /= curve_r[:, None]
        G[bad_s[:, j]] = np.nan
        R[bad_s[:, j]] = np.nan
        return G, R

    R_all = None
    if p.denominator == 'smooth' and p.rfp_smooth_um > 0:             # the smoothed denominator of stage B
        R_all = np.full((T, Z, N), np.nan, np.float32)

        def rel(j):
            _, R = load_z(j)
            with np.errstate(all='ignore'):
                R_all[:, j] = R / np.where(rref[j] > 0, rref[j], np.nan)[None]
        list(pool.map(rel, range(Z)))
        R_all = smooth_frames(R_all.reshape(T, Z, Hb, Wb), sigma_vox(p.rfp_smooth_um, voxel_um), pool=pool).reshape(T, Z, N)
    if verbose:
        print(f'[pooling] inputs rebuilt in {time.time() - t0:.0f}s ({T} volumes, {Z} planes, {int(pool_m.sum())} pool voxels)',
              flush=True)

    W = {s: voxel_weights(s, gref, var_g, valid) for s in schemes}
    accs = {s: pooled_mod.Accumulator(T, N) for s in schemes}

    def plane(j):
        G, R = load_z(j)
        R_den = None if R_all is None else (R_all[:, j] * rref[j][None]).astype(np.float32)
        return j, G, R, R_den

    for j0 in range(0, Z, max(1, n_jobs)):
        for j, G, R, R_den in pool.map(plane, range(j0, min(Z, j0 + max(1, n_jobs)))):
            for s in schemes:
                w = W[s][j]
                # scaling every per-voxel quantity by w turns the plain sums of the Accumulator into weighted ones:
                # sum w G / sum w R, cover = weighted fraction present, expected variance = sum w^2 var
                accs[s].add(G * w[None], R * w[None], None if R_den is None else R_den * w[None],
                            rref[j] * w, gref[j] * w, sig_g[j] * w, pool_m[j] & (w > 0))
    del R_all
    pool.shutdown()

    use_pre = (pp.meta.get('baseline') or {}).get('source') == 'pre_encounter'
    window = tuple(pp.meta['baseline']['window']) if use_pre else None
    zp = nearest = None
    if E.has('zncc_patch_tz') and p.patch_zncc_floor is not None:
        with np.errstate(all='ignore'):
            zp = np.nanmean(np.asarray(E.zncc_patch_tz, np.float32)[:, zsel], axis=1)
        _, nearest = voxel_patches(np.asarray(E.patch_bounds), np.asarray(E.patch_centers), Hb, Wb, int(p.bin_hw))
    g_rfp = (np.asarray(pp.global_rfp, np.float32) / (curve_r if corr_r else 1.0)).astype(np.float32)
    modes = np.asarray(pp.rfp_mode_t, np.float32) if pp.has('rfp_mode_t') else None
    out, wsum = {}, {}
    for name, s, ov in configs:
        pv = PreprocParams.from_dict({**p.to_dict(), **(ov or {})})
        out[name] = pooled_mod.run_pooled(accs[s], (Hb, Wb), frame_ok, fps, pv, window, zp, nearest, g_rfp, modes)
        w = W[s][pool_m]
        wsum[name] = {'frac_voxels_used': float((w > 0).mean()),
                      # Kish effective sample size relative to the number of pool voxels (1 = all count equally)
                      'effective_voxel_frac': float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12) / max(w.size, 1))}
        if verbose:
            print(f"[pooling] {name:22s} footprint {int(out[name]['pooled_valid'].sum())} px, A-P columns "
                  f"{int(out[name]['pooled_ap_valid'].sum())}, voxels used {100 * wsum[name]['frac_voxels_used']:.0f}%", flush=True)
    return {'schemes': out, 'pp': pp, 'weights_summary': wsum, 'runtime_s': time.time() - t0}
