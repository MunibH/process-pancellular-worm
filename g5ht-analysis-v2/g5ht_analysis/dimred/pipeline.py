"""Standard, reproducible dimensionality-reduction recipe for one dataset.

    from g5ht_analysis.dimred.pipeline import run
    res = run('/path/worm.nd2')                    # -> <OUT_DIR>/dimred/default/

Steps (all logged with timings):
  0. data: dR/R0 (optionally slow-detrended), spatial-scale sweep -> NaN-aware 3-D Gaussian
     smoothing + pooling, noise scaling, epochs, ROI labels, QC traces
  per window ('all', 'peri', 'pre', 'post'; light windows skip DMD / complex PCA / epoch capture):
  1. dimensionality: SVCA joint / pre / post (short epochs capped), shuffle-null parallel
     analysis, bi-CV rank curve
  2. PCA (epoch_weighting, default 'union' of per-epoch reliable subspaces) + epoch capture
  3. spatial ICA (restarts -> stability)
  4. NMF (K by split-half reproducibility; non-negative ROI-like maps and time courses)
  5. parcellation (K = finest reproducible AND held-out-predictive; a fallback K is always written)
  6. DMD (rank by held-out prediction gain; joint + per epoch; bootstrap eigenvalues)
  7. complex PCA + propagation speed/direction
  8. reliability (split-half, block bootstrap) and artifact screens -> suspect flags
  9. spatiotemporal dynamics (parcel lag vs distance, encounter onset spread)
  'all' only:
 10. encounter coding directions (pre - baseline, post onset - baseline)
 11. global signal + decompositions of the residual (PCA / ICA / NMF / parcels)
 outputs: dimred/<run>/<window>/{<method>.npz/json, summary.json, validation.json, figures/},
          dimred/<run>/{components.h5, features.csv, features_long.csv, rois.csv, summary.json,
          report.html, log.txt, voxels.npz}
"""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd

from . import dynamics as dyn
from . import methods as M
from . import validation as V
from .constants import EPOCHS, LIGHT_WINDOW_SKIP, DimRedConfig
from .data import DimRedData, from_inputs, load_inputs, restrict_rows, window_rows

DEFAULT_METHODS = ('pca', 'ica', 'nmf', 'parcels', 'dmd', 'cpca', 'coding')
RESIDUAL_METHODS = ('pca', 'ica', 'nmf', 'parcels')


class _Timer:
    def __init__(self, verbose=True):
        self.t0 = time.time()
        self.verbose = verbose
        self.log = []

    def __call__(self, msg):
        line = f'[dimred +{time.time() - self.t0:6.0f}s] {msg}'
        self.log.append(line)
        if self.verbose:
            print(line, flush=True)


def run_dir(d_or_out: str, run: str) -> str:
    """<OUT_DIR>/dimred[_<tag>]/<run> (tag = env G5HT_TAG, like the preprocess folder)."""
    from g5ht_processing.preproc.params import output_tag
    return os.path.join(d_or_out, 'dimred' + output_tag(), run)


# ======================================================================== one window
def run_window(d: DimRedData, cfg: DimRedConfig, methods, log, skip=(), light: bool = False,
               seed: Optional[int] = None) -> SimpleNamespace:
    """The validated recipe on one DimRedData (one window / variant)."""
    seed = cfg.seed if seed is None else seed
    n_boot = max(3, cfg.n_boot // 4) if light else cfg.n_boot
    val = {}
    nc = int(min(cfg.max_rank, d.fit_rows.sum() - 2, d.V - 1))

    # ---------------------------------------------------------------- 1. dimensionality
    val['svca'] = {'joint': V.svca(d, nc, seed=seed)}
    for e in EPOCHS:
        val['svca'][e] = V.svca(d, nc, epoch=e, seed=seed)
    val['null'] = V.shuffle_null(d, nc, cfg.n_shuffles, seed=seed)
    # per-epoch ranks for the union PCA: short epochs are capped (see validation.epoch_rank)
    er = {e: V.epoch_rank(d, val['svca'][e], e, cfg, seed) for e in EPOCHS}
    val['epoch_rank'] = er
    d.epoch_ranks = {e: r['rank'] for e, r in er.items() if r['rank'] > 0}
    if not d.epoch_ranks:                                    # no encounter: one epoch
        d.epoch_ranks = {'post': max(1, V.svca_rank(val['svca']['joint']))}
    log('SVCA plateau rank (reliable dims, shared variance): ' + ', '.join(
        f"{k}={v.get('n_plateau', 0)} ({v.get('n_reliable', 0)}{'+ saturated' if v.get('saturated') else ''}, "
        f"{100 * (v.get('shared_frac') or np.nan):.0f}%)" for k, v in val['svca'].items()) +
        '; epoch ranks used: ' + ', '.join(f"{e}={r['rank']}{'' if r['trusted'] else ' (capped: %.0f s)' % r['seconds']}"
                                           for e, r in er.items()))
    log(f"parallel analysis rank={val['null']['n_significant']}, participation ratio={val['null']['participation_ratio']:.1f}")
    choice = V.choose_rank(val['svca']['joint'], er, val['null'], cfg)

    # ---------------------------------------------------------------- 2. PCA
    k_req = choice['rank'] if cfg.epoch_weighting != 'union' else nc
    pca = M.fit_pca(d, k_req, seed=seed)
    if cfg.epoch_weighting == 'union':
        choice['rank'] = pca.k
        parts = ' + '.join(f'{e} {r}' for e, r in (d.epoch_ranks or {}).items())
        choice['rule'] = f'union of per-epoch reliable subspaces ({parts} + step, minus shared) = {pca.k}'
    k = pca.k
    val['rank'] = choice
    log(f"PCA ({pca.params['weighting']}): rank {k}; VE total {pca.ve_total:.3f}, "
        f"pre {pca.ve_epoch.get('pre', {}).get('total', np.nan):.3f}, post {pca.ve_epoch.get('post', {}).get('total', np.nan):.3f}")
    ranks = sorted(set([1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, k]) & set(range(1, nc + 1)))
    val['cv'] = V.cv_rank_curve(d, ranks, seed=seed)
    val['cv']['ceiling_noise_model'] = val['cv']['ceiling']
    val['cv']['ceiling'] = {e: val['svca'][e]['shared_frac'] for e in ('joint', 'pre', 'post')}
    if 'epoch_capture' not in skip and all(d.epoch_rows(e).sum() > 15 for e in EPOCHS):
        val['epoch_capture'] = V.epoch_capture(d, sorted(set([2, 4, 8, k, min(nc, 2 * k)])), seed=seed)
        log(f"bi-CV best rank {val['cv']['best_rank']}; epoch capture at rank {k}: " +
            ', '.join(f"{w}: pre {v['pre'][-1]:.2f}/post {v['post'][-1]:.2f}" for w, v in val['epoch_capture']['ratio'].items()))
    else:
        log(f"bi-CV best rank {val['cv']['best_rank']}")
    decs = {'pca': pca}

    def pca_fit(dd, rows):
        return M.fit_pca(dd, k, rows=rows, seed=seed)

    rel = {'pca': {'split_half': V.split_half(d, pca_fit, pca),
                   'bootstrap': V.bootstrap_stability(d, pca_fit, pca, n_boot, seed)}}
    log('PCA reliability done')

    # ---------------------------------------------------------------- 3. ICA
    if 'ica' in methods and 'ica' not in skip and k >= 3:
        ica = M.fit_ica(d, k, pca=pca, restarts=cfg.ica_restarts, seed=seed)
        decs['ica'] = ica

        def ica_fit(dd, rows):
            return M.fit_ica(dd, k, pca=M.fit_pca(dd, k, rows=rows, seed=seed), restarts=1, seed=seed)

        rel['ica'] = {'split_half': V.split_half(d, ica_fit, ica),
                      'bootstrap': V.bootstrap_stability(d, ica_fit, ica, max(3, n_boot // 2), seed)}
        log(f"ICA: median restart stability {np.median(ica.extras['stability']):.2f}")

    # ---------------------------------------------------------------- 4. NMF
    if 'nmf' in methods and 'nmf' not in skip:
        sw = V.nmf_k_sweep(d, cfg.nmf_ks, restarts=1, seed=seed)
        val['nmf_sweep'] = sw
        K = cfg.n_nmf or sw['best_k']
    if 'nmf' in methods and 'nmf' not in skip and K is None:
        val['nmf_note'] = f"no reproducible K (best split-half r {np.nanmax(sw['split_half_r']):.2f} < {sw['min_r']}): NMF not fitted"
        log('NMF: ' + val['nmf_note'])
    elif 'nmf' in methods and 'nmf' not in skip:
        K = int(K)
        nmf = M.fit_nmf(d, K, restarts=cfg.nmf_restarts, seed=seed)
        decs['nmf'] = nmf

        def nmf_fit(dd, rows):
            return M.fit_nmf(dd, K, rows=rows, restarts=1, seed=seed)

        rel['nmf'] = {'split_half': V.split_half(d, nmf_fit, nmf),
                      'bootstrap': V.bootstrap_stability(d, nmf_fit, nmf, max(3, n_boot // 2), seed)}
        log(f"NMF: K={K} (sweep best {sw['best_k']}), split-half r {np.mean(rel['nmf']['split_half']['spatial_r']):.2f}, "
            f"restart stability {np.median(nmf.extras['stability']):.2f}")

    # ---------------------------------------------------------------- 5. parcels
    if 'parcels' in methods:
        ks = [kk for kk in cfg.parcel_ks if kk < d.V]
        sweep = V.parcel_k_sweep(d, ks, embed_k=k, seed=seed)
        K = int(cfg.n_parcels or sweep['best_k'])
        par = M.fit_parcels(d, K, pca)
        decs['parcels'] = par
        val['parcel_sweep'] = sweep
        kl = list(sweep['ks'])
        ari = float(sweep['split_half_ari'][kl.index(K)]) if K in kl else _parcel_split_half(d, K, k, seed)
        rel['parcels'] = {'split_half_ari': ari, 'reproducible': bool(sweep.get('reproducible', ari >= sweep['min_ari']))}
        if not rel['parcels']['reproducible'] and cfg.parcel_fallback_k and cfg.parcel_fallback_k != K:
            decs['parcels_fixed'] = M.fit_parcels(d, int(cfg.parcel_fallback_k), pca)
            decs['parcels_fixed'].params['note'] = 'fixed anatomical-scale K (no reproducible K in the sweep)'
        log(f"parcels: K={K} (sweep best {sweep['best_k']}, reproducible={rel['parcels']['reproducible']}), "
            f"split-half ARI {ari:.2f}")

    # ---------------------------------------------------------------- 6. DMD
    if 'dmd' in methods and 'dmd' not in skip:
        try:
            sw = V.dmd_rank_sweep(d, pca, delays=cfg.dmd_delays, tls=cfg.dmd_tls, horizon_s=cfg.dmd_horizon_s)
            r_dmd = int(cfg.dmd_rank or sw['best_rank'])
            val['dmd_sweep'] = sw
            decs['dmd'] = M.fit_dmd(d, pca, r_dmd, cfg.dmd_delays, cfg.dmd_tls, n_boot=n_boot, seed=seed)
            val['dmd_epochs'] = {}
            for e in EPOCHS:
                try:
                    val['dmd_epochs'][e] = M.fit_dmd(d, pca, r_dmd, cfg.dmd_delays, cfg.dmd_tls, epoch=e)
                except ValueError as ex:
                    log(f'DMD {e}: skipped ({ex})')
            log(f"DMD rank {r_dmd} (prediction gain {np.nanmax(sw['gain']):+.4f}; any gain: {sw['any_gain']})")
        except ValueError as ex:
            log(f'DMD skipped ({ex})')

    # ---------------------------------------------------------------- 7. complex PCA
    if 'cpca' in methods and 'cpca' not in skip:
        cp = M.fit_cpca(d, pca, k=cfg.cpca_k, band=cfg.cpca_band)
        decs['cpca'] = cp
        val['propagation'] = [dyn.propagation(d, cp, m, seed=seed) for m in range(min(3, cp.k))]
        log('complex PCA: ' + '; '.join(f"mode {p['mode'] + 1}: {p['model']} {p['speed_um_s']:.2f} um/s "
                                        f"[{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}] R={p['R']:.2f} "
                                        f"standing={p['standing_index']:.2f} ({p['direction']})"
                                        for p in val['propagation']))

    # ---------------------------------------------------------------- 8. screens + flags
    val['screens'], val['flags'], val['flags_posture'], val['posture_verdict'] = {}, {}, {}, {}
    cutoff = getattr(d, 'lowpass_hz', None) or cfg.__dict__.get('_lowpass_hz')
    excess = None
    if d.out_dir:
        from ..artifacts.posture_amplitude import load_excess
        excess = load_excess(d.out_dir)
    for name, dec in decs.items():
        qc = V.qc_confounds(d, dec)
        sp = V.spatial_screens(d, dec)
        spec = V.spectral_screens(d, dec, cutoff)
        val['screens'][name] = {'qc': qc, 'spatial': sp, 'spectral': spec}
        val['flags'][name] = V.flag_suspect(dec, qc, sp, rel.get(name))
        val['flags_posture'][name] = V.flag_posture(dec, qc)
        if excess is not None:
            from .posture_verdict import component_verdicts
            val['posture_verdict'][name] = component_verdicts(dec.spatial_scaled, d.zyx, d.grid_shape, excess, val['flags_posture'][name])
    val['reliability'] = rel
    log('screens: ' + ', '.join(f'{n}: {sum(bool(f) for f in fl)}/{len(fl)} flagged' for n, fl in val['flags'].items())
        + '; posture-coupled: ' + ', '.join(f'{n}: {sum(bool(f) for f in fl)}/{len(fl)}' for n, fl in val['flags_posture'].items()))
    if val['posture_verdict']:
        from .posture_verdict import verdict_text
        for name, vs in val['posture_verdict'].items():
            items = [f"{decs[name].labels[i] if decs[name].labels else i + 1}: {verdict_text(v)}" for i, v in enumerate(vs) if v['verdict'] != 'not posture-coupled']
            if items:
                log(f'posture verdict ({name}): ' + '; '.join(items))

    # ---------------------------------------------------------------- 9. dynamics
    if 'parcels' in decs and not light:
        val['lag_distance'] = dyn.lag_distance(d, decs['parcels'])
        val['onset'] = dyn.onset_spread(d, decs['parcels'])
        val['onset_fit'] = dyn.onset_fit(val['onset'])
        log(f"lag-distance: wave v={val['lag_distance'].get('wave_speed_um_s', np.nan):.2f} um/s "
            f"(R2 {val['lag_distance'].get('wave_r2', np.nan):.2f}) vs diffusion D="
            f"{val['lag_distance'].get('apparent_D_um2_s', np.nan):.0f} um2/s (R2 {val['lag_distance'].get('diff_r2', np.nan):.2f})")

    res = SimpleNamespace(d=d, decs=decs, val=val, cfg=cfg, window=d.window, resid=None)
    res.summary = summarize(res)
    return res


# ======================================================================== whole run
def run(target=None, cfg: Optional[DimRedConfig] = None, d: Optional[DimRedData] = None, out: Optional[str] = None,
        figures: bool = True, verbose: bool = True, methods=DEFAULT_METHODS, inputs: Optional[dict] = None,
        windows=None):
    """Run the standard recipe. Pass an nd2/OUT_DIR ``target`` (or preloaded ``inputs``) or a prebuilt ``d``.

    Returns:
        SimpleNamespace(d, decs, val, summary, out, results {window: window result}, sweep, log)
        where ``decs``/``val``/``summary`` are those of the 'all' window.
    """
    cfg = cfg or (d.cfg if d is not None else DimRedConfig())
    log = _Timer(verbose)
    sweep = None
    if d is None:
        inputs = inputs or load_inputs(target, cfg, verbose=verbose)
        if cfg.smooth_um is None:
            sweep = V.scale_sweep(inputs, cfg, seed=cfg.seed, verbose=verbose)
            sigma = sweep['chosen_sigma_um']
            log(f"scale sweep: chosen sigma {sigma:g} um "
                f"({', '.join(f'{s:g}um r={r:.2f}' for s, r in zip(sweep['sigma_um'], sweep['split_half_r_top']))})")
        else:
            sigma = float(cfg.smooth_um)
        d = from_inputs(inputs, cfg, smooth_um=sigma, verbose=verbose)
        d.lowpass_hz = inputs.get('lowpass_hz')
    out = out or (run_dir(d.out_dir, cfg.run) if d.out_dir else None)
    log(f'data: {d.V} voxels ({d.smooth_um:g} um smoothing, pool {d.pool}), {int(d.fit_rows.sum())} fit frames')

    windows = list(windows if windows is not None else cfg.windows)
    if d.encounter_frame is None:
        windows = ['all']
    if 'all' not in windows:
        windows = ['all'] + windows
    results = {}
    for w in windows:
        if w == 'all':
            dw = d
        else:
            rows = window_rows(d.T, d.fit_rows, d.encounter_frame, d.fps, w, cfg)
            if rows.sum() < 30:
                log(f'window {w}: skipped ({int(rows.sum())} frames)')
                continue
            dw = restrict_rows(d, rows, window=w)
            dw.lowpass_hz = getattr(d, 'lowpass_hz', None)
        log(f'===== window {w}: {int(dw.fit_rows.sum())} frames')
        res_w = run_window(dw, cfg, methods, log, skip=LIGHT_WINDOW_SKIP.get(w, ()), light=(w != 'all'))
        results[w] = res_w
        if w == 'all':
            if 'coding' in methods:
                from .encounter import coding_directions, coding_summary
                cd = coding_directions(d, cfg, seed=cfg.seed)
                if cd is not None:
                    res_w.decs['coding'] = cd
                    res_w.val['flags']['coding'] = [[] for _ in range(cd.k)]
                    res_w.summary['coding'] = coding_summary(cd)
                    x = cd.extras
                    log(f"coding directions: angle pre/post {x['angle_deg']:.0f} deg; split-half r "
                        f"{np.round(x['split_half_r'], 2).tolist()}; p(null) {np.round(x['p_null'], 3).tolist()}")
            if cfg.remove_global:
                glob = M.global_component(d)
                res_w.decs['global'] = glob
                res_w.val['flags']['global'] = [[]]
                dr = M.remove_global(d, glob, window='residual')
                dr.lowpass_hz = getattr(d, 'lowpass_hz', None)
                log(f'===== residual after the global signal (VE of global {glob.ve_total:.3f})')
                rm = [m for m in methods if m in RESIDUAL_METHODS]
                rr = run_window(dr, cfg, rm, log, skip=('dmd', 'cpca', 'epoch_capture'), light=True)
                res_w.resid = {'d': dr, 'decs': rr.decs, 'val': rr.val, 'summary': rr.summary, 'flags': rr.val['flags'],
                               'global_ve': float(glob.ve_total)}
                res_w.summary['global'] = {'ve_total': float(glob.ve_total), 'mean_dRR0': glob.extras['mean_dRR0'],
                                           'residual': {n: m['ve_total'] for n, m in rr.summary['methods'].items()}}

    top = results['all']
    res = SimpleNamespace(d=d, decs=top.decs, val=top.val, cfg=cfg, out=out, log=log.log, results=results,
                          sweep=sweep, inputs=inputs, resid=top.resid)
    res.summary = summarize_run(res)
    if out:
        save(res, figures=figures)
        log(f'saved -> {out}')
    return res


def _parcel_split_half(d, K, k, seed) -> float:
    from sklearn.metrics import adjusted_rand_score
    labs = []
    for fold in (0, 1):
        tr, _ = d.split_rows(fold, 2)
        p = M.fit_pca(d, k, rows=tr, seed=seed)
        emb = (p.spatial_scaled.T * p.extras['sv'][None]).astype(np.float32)
        labs.append(M.ward_labels(d, emb, [K])[min(K, d.V - 1)])
    return float(adjusted_rand_score(labs[0], labs[1]))


# ======================================================================== outputs
def features(res, window_prefix: bool = False) -> pd.DataFrame:
    """Per-frame feature table for downstream models (NaN on non-fitted frames)."""
    d = res.d
    t_rel = d.t_s - (d.t_s[d.encounter_frame] if d.encounter_frame is not None else 0)
    pre = f'{res.window}_' if window_prefix else ''
    df = pd.DataFrame({'frame': np.arange(d.T), 't_s': d.t_s, 't_rel_encounter_s': t_rel,
                       'frame_ok': d.fit_rows, 'epoch': np.where(d.epoch == 0, 'pre', np.where(d.epoch == 1, 'post', 'transition'))})
    variants = [('', res.decs)]
    if getattr(res, 'resid', None):
        variants.append(('resid_', res.resid['decs']))
    for vp, decs in variants:
        for name, dec in decs.items():
            if name in ('parcels', 'parcels_fixed'):
                X = dec.extras['traces_dRR0']
                for i, lab in enumerate(dec.labels):
                    df[f'{pre}{vp}{name.replace("parcels", "parcel")}_{lab}'] = X[:, i]
            elif name == 'global':
                df[f'{pre}{vp}global_dRR0'] = dec.extras['trace_dRR0']
            elif name == 'coding':
                for i, lab in enumerate(('pre', 'post', 'post_orth')):
                    df[f'{pre}coding_{lab}'] = dec.temporal[:, i]
            elif dec.is_complex:
                for i, lab in enumerate(dec.labels):
                    df[f'{pre}{vp}{name}_{i + 1}_amp'] = np.abs(dec.temporal[:, i])
                    df[f'{pre}{vp}{name}_{i + 1}_phase'] = np.angle(dec.temporal[:, i])
            else:
                for i, lab in enumerate(dec.labels):
                    df[f'{pre}{vp}{name}_{lab}'] = dec.temporal[:, i]
    return df


def features_all(res) -> pd.DataFrame:
    """Wide table: the 'all' window unprefixed plus every other window prefixed by its name."""
    df = features(res.results['all'])
    for w, r in res.results.items():
        if w == 'all':
            continue
        extra = features(r, window_prefix=True).drop(columns=['t_s', 't_rel_encounter_s', 'frame_ok', 'epoch'])
        df = df.merge(extra, on='frame', how='left')
    return df


def summarize(res) -> dict:
    d, val, decs = res.d, res.val, res.decs
    s = {'dataset': d.name, 'run': res.cfg.run, 'window': res.window, 'data': d.summary(), 'config': res.cfg.to_dict(),
         'rank': val['rank']['rank'], 'rank_rule': val['rank']['rule'],
         'epoch_rank': {e: {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                        for e, r in val.get('epoch_rank', {}).items()},
         'svca_plateau_rank': {k: v.get('n_plateau', 0) for k, v in val['svca'].items()},
         'svca_reliable': {k: v['n_reliable'] for k, v in val['svca'].items()},
         'svca_saturated': {k: bool(v.get('saturated')) for k, v in val['svca'].items()},
         'shared_variance_frac': {k: v['shared_frac'] for k, v in val['svca'].items()},
         'parallel_analysis_rank': val['null']['n_significant'],
         'participation_ratio': val['null']['participation_ratio'],
         'cv_best_rank': val['cv']['best_rank'],
         'cv_r2_at_rank': {key: float(np.interp(val['rank']['rank'], val['cv']['ranks'], val['cv'][key]))
                           for key in ('joint', 'pre', 'post')},
         'noise_ceiling': val['cv']['ceiling'],
         'methods': {n: dec.summary() for n, dec in decs.items()},
         'n_flagged': {n: int(sum(bool(f) for f in fl)) for n, fl in val['flags'].items()},
         'n_posture_coupled': {n: int(sum(bool(f) for f in fl)) for n, fl in val.get('flags_posture', {}).items()},
         'posture_verdicts': {n: {k: int(sum(v['verdict'] == k for v in vs)) for k in ('candidate biology', 'consistent with artifact', 'undetermined')}
                              for n, vs in val.get('posture_verdict', {}).items()}}
    if 'epoch_capture' in val:
        ec = val['epoch_capture']
        s['epoch_capture_at_rank'] = {w: {e: float(v[e][ec['ranks'].index(min(ec['ranks'], key=lambda r: abs(r - s['rank'])))])
                                          for e in v} for w, v in ec['ratio'].items()}
    if 'dmd' in decs:
        dm = decs['dmd']
        s['dmd'] = {'rank': dm.params['rank'], 'any_prediction_gain': val['dmd_sweep']['any_gain'],
                    'freq_hz': dm.extras['freq_hz'].tolist(), 'tau_s': dm.extras['tau_s'].tolist()}
    if 'propagation' in val:
        s['propagation'] = [{k: p[k] for k in ('mode', 'model', 'speed_um_s', 'ci95', 'R', 'R_linear', 'R_source',
                                               'source_ap_um', 'standing_index', 'freq_hz', 'direction', 'wavelength_um')}
                            for p in val['propagation']]
    if 'lag_distance' in val:
        s['lag_distance'] = {k: v for k, v in val['lag_distance'].items() if isinstance(v, float)}
    if val.get('onset_fit'):
        s['onset_fit'] = val['onset_fit']
    if 'parcels' in decs:
        s['n_parcels'] = decs['parcels'].k
        s['parcel_split_half_ari'] = res.val['reliability']['parcels']['split_half_ari']
        s['parcels_reproducible'] = res.val['reliability']['parcels'].get('reproducible')
    if 'nmf' in decs:
        s['n_nmf'] = decs['nmf'].k
        s['nmf_split_half_r'] = float(np.mean(res.val['reliability']['nmf']['split_half']['spatial_r']))
    elif 'nmf_note' in val:
        s['nmf'] = val['nmf_note']
    return s


def summarize_run(res) -> dict:
    top = res.results['all']
    s = {'dataset': res.d.name, 'run': res.cfg.run, 'config': res.cfg.to_dict(), 'data': res.d.summary(),
         'scale_sweep': (None if res.sweep is None else
                         {k: v for k, v in res.sweep.items() if k != 'split_half_r'}),
         'windows': {w: r.summary for w, r in res.results.items()}}
    # the 'all' window's headline numbers at the top level (backwards compatible keys)
    for key in ('rank', 'rank_rule', 'svca_plateau_rank', 'svca_reliable', 'svca_saturated', 'shared_variance_frac',
                'parallel_analysis_rank', 'participation_ratio', 'cv_best_rank', 'cv_r2_at_rank', 'noise_ceiling',
                'methods', 'n_flagged', 'epoch_capture_at_rank', 'dmd', 'propagation', 'lag_distance', 'onset_fit',
                'n_parcels', 'parcel_split_half_ari', 'parcels_reproducible', 'n_nmf', 'nmf_split_half_r', 'coding', 'global'):
        if key in top.summary:
            s[key] = top.summary[key]
    return s


def save_window(res_w, out: str, figures: bool = True):
    from g5ht_processing.preproc.io import write_json
    os.makedirs(out, exist_ok=True)
    for name, dec in res_w.decs.items():
        dec.save(os.path.join(out, f'{name}.npz'))
    for e, dm in res_w.val.get('dmd_epochs', {}).items():
        dm.save(os.path.join(out, f'dmd_{e}.npz'))
    if getattr(res_w, 'resid', None):
        for name, dec in res_w.resid['decs'].items():
            dec.save(os.path.join(out, 'residual', f'{name}.npz'))
        write_json(os.path.join(out, 'residual', 'summary.json'), res_w.resid['summary'])
    write_json(os.path.join(out, 'summary.json'), res_w.summary)
    val_small = {k: v for k, v in res_w.val.items() if k in ('svca', 'null', 'cv', 'epoch_capture', 'rank', 'epoch_rank',
                                                              'parcel_sweep', 'nmf_sweep', 'dmd_sweep', 'flags', 'flags_posture', 'posture_verdict')}
    # split-half / bootstrap reliability per method (compare_registrations reads validation.json['reliability'];
    # the old pipeline never wrote it, so dimred_pca_split_half_top3 was always missing)
    val_small['reliability'] = res_w.val.get('reliability', {})
    write_json(os.path.join(out, 'validation.json'), val_small)
    if res_w.d.roi is not None:
        from .compare import ap_profile, roi_profile
        for name, dec in res_w.decs.items():
            if name in ('parcels', 'parcels_fixed', 'global'):
                continue
            roi_profile(res_w.d, dec).to_csv(os.path.join(out, f'roi_profile_{name}.csv'))
            ap_profile(res_w.d, dec).to_csv(os.path.join(out, f'ap_profile_{name}.csv'))


def save(res, figures: bool = True):
    out = res.out
    os.makedirs(out, exist_ok=True)
    from g5ht_processing.preproc.io import write_json
    from .export import features_long, roi_table, write_h5
    for w, r in res.results.items():
        save_window(r, os.path.join(out, w), figures=figures)
    features_all(res).to_csv(os.path.join(out, 'features.csv'), index=False)
    features_long(res.results).to_csv(os.path.join(out, 'features_long.csv'), index=False)
    roi_table(res.results).to_csv(os.path.join(out, 'rois.csv'), index=False)
    write_json(os.path.join(out, 'summary.json'), res.summary)
    np.savez_compressed(os.path.join(out, 'voxels.npz'), zyx=res.d.zyx, grid_shape=np.array(res.d.grid_shape),
                        scale=res.d.scale, center=res.d.center, roi=res.d.roi if res.d.roi is not None else np.zeros(0),
                        noise_sigma=res.d.noise_sigma)
    try:
        write_h5(res.results, res.d, res.cfg, os.path.join(out, 'components.h5'),
                 flags_by_window={w: r.val['flags'] for w, r in res.results.items()})
    except Exception as e:  # noqa: BLE001
        print(f'[dimred] components.h5 failed: {type(e).__name__}: {e}')
    with open(os.path.join(out, 'log.txt'), 'w') as f:
        f.write('\n'.join(res.log) + '\n')
    if figures:
        from .report import make_report
        make_report(res)


def load(target: str, run: str = 'default', window: str = 'all') -> SimpleNamespace:
    """Load a saved run: decompositions of one window, the run summary, the feature tables and
    (when present) the HDF5 export (no voxel data)."""
    from g5ht_processing.preproc.io import out_dir_from
    out = run_dir(out_dir_from(target), run)
    wdir = os.path.join(out, window) if os.path.isdir(os.path.join(out, window)) else out
    decs = {}
    for f in sorted(os.listdir(wdir)):
        if f.endswith('.npz') and f != 'voxels.npz':
            decs[f[:-4]] = M.Decomposition.load(os.path.join(wdir, f))
    resid = {}
    rdir = os.path.join(wdir, 'residual')
    if os.path.isdir(rdir):
        for f in sorted(os.listdir(rdir)):
            if f.endswith('.npz'):
                resid[f[:-4]] = M.Decomposition.load(os.path.join(rdir, f))
    with open(os.path.join(out, 'summary.json')) as fh:
        summary = json.load(fh)
    h5 = os.path.join(out, 'components.h5')
    long_path = os.path.join(out, 'features_long.csv')
    return SimpleNamespace(decs=decs, resid=resid, summary=summary, features=pd.read_csv(os.path.join(out, 'features.csv')),
                           features_long=pd.read_csv(long_path) if os.path.exists(long_path) else None,
                           h5=h5 if os.path.exists(h5) else None, out=out, window=window)
