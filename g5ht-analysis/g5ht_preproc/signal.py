"""Stage B (light, minutes): extract cache -> analysis-ready per-voxel dR/R0 + QC masks.

Order of operations (each per-z step runs in parallel threads):
  frames   ZNCC/intensity/missing/manual evidence -> frame_ok, bad_tz
  bleach   global exponential fits of RFP and GFP (applied per ``p.bleach``)
  B1       per-voxel RFP level, GFP level and noise -> global noise model var = a + b*F
  B2       per-sample RFP misregistration flags, motion/expression correction -> Q (T, voxels)
  enc      encounter: manual > metadata > confident data-inferred suggestion
  B3       baselines (pre-encounter + percentile), dR/R0, short-gap fill, zero-phase low-pass
  voxels   artifact-only validity mask with per-voxel reasons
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
from .baseline import baseline_window, r0_percentile, r0_window
from .correction import correct, fit_bleach
from .encounter import infer_encounter
from .frames import flag_bad_tz, frame_flags
from .noise import diff_sigma, expected_sigma, fit_noise_model, rfp_sample_flags
from .params import PreprocParams
from .temporal import interpolate_gaps, lowpass
from .voxels import build_valid, reason_counts

# arrays written to preprocessed.zarr: name -> chunking kind
OUTPUT_ARRAYS = {
    'ratio': '4d', 'dRR0': '4d', 'dRR0_filtered': '4d', 'bad_sample': '4d', 'filled': '4d',
    'zmip': 'thw',
    'valid_mask': 'zhw', 'exclude_reason': 'zhw', 'R0_pre': 'zhw', 'R0_pct': 'zhw',
    'rfp_ref': 'zhw', 'gfp_ref': 'zhw', 'expected_noise': 'zhw', 'weight': 'zhw',
    'snr_map': 'zhw', 'noise_map': 'zhw', 'finite_frac': 'zhw', 'beta_motion': 'zhw',
    'rfp_excess': 'zhw', 'bad_sample_frac': 'zhw', 'tissue_frac': 'zhw', 'sat_frac': 'zhw',
    'rfp_ref_native': 'native', 'valid_mask_native': 'native',
    'bad_tz': 'small', 'zncc_tz': 'small', 'bad_z': 'small', 'frame_ok': 'small',
    'bad_reason_t': 'small', 't_s': 'small', 'bleach_rfp': 'small', 'bleach_gfp': 'small',
    'global_rfp': 'small', 'global_gfp': 'small', 'global_signal': 'small',
    'missing_frac_t': 'small',
}


def _log(msg, verbose=True):
    if verbose:
        print(f'[signal {datetime.now():%H:%M:%S}] {msg}', flush=True)


def run_signal(out_dir: str, p: PreprocParams, n_jobs: int = 8, z_sel=None, write: bool = True,
               extract=None, behavior='auto', figures: bool | None = None, verbose: bool = True):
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
    frame_ok, reason_t = frame_flags(bad_tz, bad_z, global_rfp, missing_t, manual, p, fps)
    _log(f'frames: {int((~frame_ok).sum())}/{T} bad frames, {int(bad_tz.sum())} bad (t,z), '
         f'{int(bad_z.sum())} chronic bad planes', verbose)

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
    bad_s = np.zeros((T, Z, N), bool)

    def b2(j):
        G, R = load_z(j)
        flags, excess = rfp_sample_flags(R, sigR_exp[j], fps, p.sample_z_k, p.rfp_slow_dev_max,
                                         p.rfp_slow_hz, gfac)
        n_fin = np.isfinite(R).sum(0)
        bsf = flags.sum(0) / np.maximum(n_fin, 1)
        G[flags] = np.nan
        R[flags] = np.nan
        Q, beta = correct(G, R, rref[j], p.correction, fps, p.regress_hp_hz)
        Q_all[:, j] = Q
        bad_s[:, j] = flags
        core = cand[j]
        with np.errstate(all='ignore'):
            if core.sum() >= 5:
                qn = Q[:, core] / np.nanmedian(Q[:, core], axis=0)
                gq = np.nanmedian(qn, axis=1)
            else:
                gq = np.full(T, np.nan)
        return excess, bsf.astype(np.float32), beta, gq

    B2 = list(pool.map(b2, range(Z)))
    rfp_excess = np.stack([b[0] for b in B2])
    bad_sample_frac = np.stack([b[1] for b in B2])
    beta = np.stack([b[2] for b in B2])
    with np.errstate(all='ignore'):
        global_signal = np.nanmedian(np.stack([b[3] for b in B2], 1), axis=1)
    _log(f'per-sample RFP flags: {100 * bad_s.sum() / max(1, np.isfinite(Q_all).sum() + bad_s.sum()):.2f}% '
         f'of samples (correction={p.correction}, bleach={p.bleach})', verbose)

    # ------------------------------------------------------------------ encounter + window
    if isinstance(behavior, str) and behavior == 'auto':
        behavior = context.load_behavior_safe(out_dir, verbose=verbose)
    sig = context.behavior_signals(behavior, T)
    sig['global_signal'] = global_signal
    suggestion = infer_encounter(sig, fps, p)
    enc = ann.resolve_encounter(out_dir, suggestion, p.use_auto_encounter)
    for w in enc['warnings']:
        _log(f'WARNING: {w}', verbose)
    win = baseline_window(frame_ok, fps, enc['frame'], p)
    use_pre = win['window'] is not None
    _log(f"encounter: {enc['frame']} ({enc['source']}); suggestion {suggestion['frame']} "
         f"(confidence {suggestion['confidence']}); baseline: "
         f"{'pre-encounter ' + str(win['window']) if use_pre else 'percentile (' + win['reason'] + ')'}",
         verbose)

    # ------------------------------------------------------------------ B3: baselines + filtering
    dRR0 = np.full((T, Z, N), np.nan, np.float32)
    dRR0_f = np.full((T, Z, N), np.nan, np.float32)
    filled = np.zeros((T, Z, N), bool)
    max_fill = int(round(p.max_fill_s * fps))
    ok_rows = frame_ok

    def b3(j):
        Q = Q_all[:, j]
        Qf, fill = interpolate_gaps(Q, max_fill)
        Q_lp = lowpass(Qf, fps, p.lowpass_hz, p.lowpass_order)
        r0p = r0_percentile(Q_lp, ok_rows, p.baseline_percentile)
        r0w = (r0_window(Q, ok_rows, win['window'], p.min_baseline_sample_frac) if use_pre
               else np.full(N, np.nan, np.float32))
        R0 = r0w if use_pre else r0p
        with np.errstate(all='ignore'):
            R0s = np.where(R0 > 0, R0, np.nan)
            d = Q / R0s - 1.0
            df = Q_lp / R0s - 1.0
            resid = d - df
            snr = np.nanvar(df, axis=0) / np.nanvar(resid, axis=0)
            noise = np.nanstd(resid, axis=0)
            fin = np.isfinite(d[ok_rows]).mean(0) if ok_rows.any() else np.zeros(N)
        dRR0[:, j] = d
        dRR0_f[:, j] = df
        filled[:, j] = fill
        return r0p, r0w, snr.astype(np.float32), noise.astype(np.float32), fin.astype(np.float32)

    B3 = list(pool.map(b3, range(Z)))
    pool.shutdown()
    R0_pct = np.stack([b[0] for b in B3])
    R0_pre = np.stack([b[1] for b in B3])
    snr = np.stack([b[2] for b in B3])
    noise_map = np.stack([b[3] for b in B3])
    finite_frac = np.stack([b[4] for b in B3])
    R0 = R0_pre if use_pre else R0_pct

    # ------------------------------------------------------------------ voxel validity
    shp = (Z, Hb, Wb)
    maps = {'tissue_frac': tissue_frac, 'rfp_ref': rref.reshape(shp),
            'rel_noise': rel_noise.reshape(shp), 'rfp_excess': rfp_excess.reshape(shp),
            'bad_sample_frac': bad_sample_frac.reshape(shp), 'sat_frac': sat_frac,
            'finite_frac': finite_frac.reshape(shp), 'r0_missing': ~(R0.reshape(shp) > 0)}
    valid, reason, vinfo = build_valid(maps, bad_z, p)
    inval = ~valid.reshape(Z * N)
    for arr in (Q_all, dRR0, dRR0_f):
        arr.reshape(T, Z * N)[:, inval] = np.nan
    with np.errstate(all='ignore'):
        w = 1.0 / np.square(rel_noise)
        med_w = np.nanmedian(w.reshape(-1)[~inval]) if (~inval).any() else 1.0
        weight = np.where(valid.reshape(Z, N), w / med_w, 0).astype(np.float32)
    dRR0_f4 = dRR0_f.reshape(T, Z, Hb, Wb)
    with np.errstate(all='ignore'), _quiet():
        zmip = np.nanmax(dRR0_f4, axis=1).astype(np.float32)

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
        'voxel_size_um_zyx': E.meta.get('voxel_size_um_zyx'), 'source_attrs': E.meta.get('source_attrs', {}),
        'frame_indices': E.meta.get('frame_indices'), 'extract_created_at': E.meta.get('created_at'),
        'encounter': {**{k: enc[k] for k in ('frame', 'source', 'confidence')},
                      'time_s': float(t_s[enc['frame']]) if enc['frame'] is not None and 0 <= enc['frame'] < T else None,
                      'warnings': enc['warnings']},
        'encounter_suggestion': suggestion,
        'baseline': {'source': 'pre_encounter' if use_pre else 'percentile', 'window': win['window'],
                     'guard_s': win['guard_s'], 'n_good_frames': win['n_good'], 'reason': win['reason'],
                     'percentile': p.baseline_percentile},
        'noise_model': {'rfp': [aR, bR], 'gfp': [aG, bG]},
        'bleach_fit': {'rfp': info_r, 'gfp': info_g, 'applied': p.bleach},
        'mask': {'gmm_threshold': vinfo['gmm_threshold'], 'rfp_excess_threshold': vinfo['rfp_excess_threshold'],
                 'n_tissue_voxels': n_tissue, 'n_valid_voxels': int(valid.sum()),
                 'pct_valid_of_tissue': 100.0 * valid.sum() / max(n_tissue, 1), 'excluded_by_reason': counts},
        'frames': {'n_bad': int((~frame_ok).sum()), 'n_manual': int(manual.sum()),
                   'n_bad_tz': int(bad_tz.sum()), 'bad_z': np.flatnonzero(bad_z).tolist()},
        'runtime_s': round(time.time() - t0, 1),
        'diag': {'noise_rfp': diagR, 'noise_gfp': diagG, 'gmm': vinfo['gmm_diag']},
    }

    res = SimpleNamespace(
        ratio=Q_all.reshape(T, Z, Hb, Wb), dRR0=dRR0.reshape(T, Z, Hb, Wb), dRR0_filtered=dRR0_f4,
        bad_sample=bad_s.reshape(T, Z, Hb, Wb), filled=filled.reshape(T, Z, Hb, Wb), zmip=zmip,
        valid_mask=valid, exclude_reason=reason, R0_pre=R0_pre.reshape(shp), R0_pct=R0_pct.reshape(shp),
        rfp_ref=rref.reshape(shp), gfp_ref=gref.reshape(shp),
        expected_noise=rel_noise.reshape(shp).astype(np.float32), weight=weight.reshape(shp),
        snr_map=snr.reshape(shp), noise_map=noise_map.reshape(shp), finite_frac=finite_frac.reshape(shp),
        beta_motion=beta.reshape(shp), rfp_excess=rfp_excess.reshape(shp),
        bad_sample_frac=bad_sample_frac.reshape(shp), tissue_frac=tissue_frac, sat_frac=sat_frac,
        rfp_ref_native=rfp_native, valid_mask_native=vm_native,
        bad_tz=bad_tz, zncc_tz=zncc, bad_z=bad_z, frame_ok=frame_ok, bad_reason_t=reason_t, t_s=t_s,
        bleach_rfp=curve_r, bleach_gfp=curve_g, global_rfp=global_rfp, global_gfp=global_gfp,
        global_signal=global_signal, missing_frac_t=missing_t,
        meta=meta, fps=fps, encounter_frame=enc['frame'], out_dir=out_dir,
        cfg=SimpleNamespace(fps=fps), behavior=behavior, enc_signals=sig,
    )
    _log(f"valid voxels: {meta['mask']['n_valid_voxels']} "
         f"({meta['mask']['pct_valid_of_tissue']:.1f}% of tissue); {meta['runtime_s']}s", verbose)
    if write:
        write_output(res, out_dir, verbose=verbose)
        if p.save_figures if figures is None else figures:
            from . import qc
            qc.make_report(res, out_dir, behavior=behavior)
    return res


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
        data = np.asarray(getattr(res, name))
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
    io.put(grp, 'bad_sample_frac_t', res.bad_sample[:, res.valid_mask].mean(1).astype(np.float32))
    beh = context.behavior_signals(res.behavior, T) if getattr(res, 'behavior', None) is not None else {}
    vel = getattr(res.behavior, 'velocity_confocal', None) if getattr(res, 'behavior', None) is not None else None
    if vel is not None:
        v = np.asarray(vel, float).ravel()[:T]
        beh['velocity'] = np.concatenate([v, np.full(T - len(v), np.nan)])
    for k, v in beh.items():
        if v is not None:
            io.put(grp, f'beh_{k}', np.asarray(v, np.float32))
    io.set_attrs(grp, res.meta)
    io.commit(path)
    io.write_json(os.path.join(io.qc_dir(out_dir), 'encounter_suggestion.json'),
                  res.meta['encounter_suggestion'])
    _log(f'wrote {path}', verbose)
    return path


def voxel_variants(E, pp, z: int, y: int, x: int, p: PreprocParams,
                   modes=('ratio', 'ratio_static', 'regress'), lowpass_hz=None) -> dict:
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
    drop = ~np.asarray(pp.frame_ok, bool) | np.asarray(pp.bad_tz)[:, z] | np.asarray(pp.bad_sample)[:, z, y, x]
    G[drop] = np.nan
    R[drop] = np.nan
    fps = pp.fps
    cut = p.lowpass_hz if lowpass_hz is None else lowpass_hz
    win = (pp.meta.get('baseline') or {}).get('window')
    with np.errstate(all='ignore'):
        rref = np.array([np.nanmedian(R)], np.float32)
    for mode in modes:
        Q, _ = correct(G, R, rref, mode, fps, p.regress_hp_hz)
        Qf, _ = interpolate_gaps(Q, int(round(p.max_fill_s * fps)))
        Q_lp = lowpass(Qf, fps, cut, p.lowpass_order)
        ok = np.asarray(pp.frame_ok, bool)
        R0 = (r0_window(Q, ok, win, 0.3) if win else r0_percentile(Q_lp, ok, p.baseline_percentile))
        with np.errstate(all='ignore'):
            out[mode] = (Q_lp[:, 0] / R0[0] - 1.0).astype(np.float32)
    return out
