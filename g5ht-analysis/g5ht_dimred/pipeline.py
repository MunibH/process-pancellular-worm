"""Standard, reproducible dimensionality-reduction recipe for one dataset.

    from g5ht_dimred.pipeline import run
    res = run('/path/worm.nd2')                    # -> <OUT_DIR>/dimred/default/

Steps (all logged with timings):
  1. data (noise-scaled dR/R0, epochs, ROI labels, QC traces)
  2. dimensionality: SVCA joint / pre / post, shuffle-null parallel analysis, bi-CV rank curve
  3. PCA (epoch_weighting, default 'union' of per-epoch reliable subspaces) + epoch capture
  4. spatial ICA (restarts -> stability)
  5. parcellation (K chosen by held-out leave-one-out prediction)
  6. DMD (rank by held-out prediction gain; joint + per-epoch; bootstrap eigenvalues)
  7. complex PCA + propagation speed/direction
  8. reliability (split-half, block bootstrap) and artifact screens -> suspect flags
  9. spatiotemporal dynamics (parcel lag vs distance, encounter onset spread)
 10. outputs: decompositions (*.npz/json), features.csv, summary.json, figures, report.html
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
from .constants import DimRedConfig
from .data import DimRedData, from_preprocessed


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
    return os.path.join(d_or_out, 'dimred', run)


def run(target=None, cfg: Optional[DimRedConfig] = None, d: Optional[DimRedData] = None, out: Optional[str] = None,
        figures: bool = True, verbose: bool = True, methods=('pca', 'ica', 'parcels', 'dmd', 'cpca')):
    """Run the standard recipe. Pass an nd2/OUT_DIR ``target`` or a prebuilt ``d``.

    Returns:
        SimpleNamespace(d, decs {method: Decomposition}, val {...}, summary dict, out dir)
    """
    cfg = cfg or (d.cfg if d is not None else DimRedConfig())
    log = _Timer(verbose)
    if d is None:
        d = from_preprocessed(target, cfg, verbose=verbose)
    out = out or (run_dir(d.out_dir, cfg.run) if d.out_dir else None)
    log(f'data: {d.V} voxels, {int(d.fit_rows.sum())} fit frames')
    val = {}

    # ---------------------------------------------------------------- 2. dimensionality
    val['svca'] = {'joint': V.svca(d, cfg.max_rank, seed=cfg.seed)}
    for e in ('pre', 'post'):
        val['svca'][e] = V.svca(d, cfg.max_rank, epoch=e, seed=cfg.seed)
    # union PCA uses each epoch's own plateau rank (small within-epoch structure keeps its dims)
    d.epoch_ranks = {e: max(1, V.svca_rank(val['svca'][e])) for e in ('pre', 'post') if V.svca_rank(val['svca'][e])}
    log('SVCA plateau rank (reliable dims, shared variance): ' + ', '.join(
        f"{k}={v.get('n_plateau', 0)} ({v.get('n_reliable', 0)}{'+ saturated' if v.get('saturated') else ''}, "
        f"{100 * (v.get('shared_frac') or np.nan):.0f}%)" for k, v in val['svca'].items()))
    val['null'] = V.shuffle_null(d, cfg.max_rank, cfg.n_shuffles, seed=cfg.seed)
    log(f"parallel analysis rank={val['null']['n_significant']}, participation ratio={val['null']['participation_ratio']:.1f}")
    choice = V.choose_rank(val['svca']['joint'], {e: val['svca'][e] for e in ('pre', 'post')}, val['null'], cfg)

    # ---------------------------------------------------------------- 3. PCA
    k_req = choice['rank'] if cfg.epoch_weighting != 'union' else cfg.max_rank
    pca = M.fit_pca(d, k_req, seed=cfg.seed)
    if cfg.epoch_weighting == 'union':
        choice['rank'] = pca.k
        parts = ' + '.join(f'{e} {r}' for e, r in (d.epoch_ranks or {}).items())
        choice['rule'] = f'union of per-epoch reliable subspaces ({parts} + step, minus shared) = {pca.k}'
    k = pca.k
    val['rank'] = choice
    log(f"PCA ({pca.params['weighting']}): rank {k}; VE total {pca.ve_total:.3f}, "
        f"pre {pca.ve_epoch.get('pre', {}).get('total', np.nan):.3f}, post {pca.ve_epoch.get('post', {}).get('total', np.nan):.3f}")
    ranks = sorted(set([1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, k]) & set(range(1, cfg.max_rank + 1)))
    val['cv'] = V.cv_rank_curve(d, ranks, seed=cfg.seed)
    val['cv']['ceiling_noise_model'] = val['cv']['ceiling']
    val['cv']['ceiling'] = {e: val['svca'][e]['shared_frac'] for e in ('joint', 'pre', 'post')}
    val['epoch_capture'] = V.epoch_capture(d, sorted(set([2, 4, 8, k, min(cfg.max_rank, 2 * k)])), seed=cfg.seed)
    log(f"bi-CV best rank {val['cv']['best_rank']}; epoch capture at rank {k}: " +
        ', '.join(f"{w}: pre {v['pre'][-1]:.2f}/post {v['post'][-1]:.2f}" for w, v in val['epoch_capture']['ratio'].items()))
    decs = {'pca': pca}

    def pca_fit(dd, rows):
        return M.fit_pca(dd, k, rows=rows, seed=cfg.seed)

    rel = {'pca': {'split_half': V.split_half(d, pca_fit, pca),
                   'bootstrap': V.bootstrap_stability(d, pca_fit, pca, cfg.n_boot, cfg.seed)}}
    log('PCA reliability done')

    # ---------------------------------------------------------------- 4. ICA
    if 'ica' in methods:
        ica = M.fit_ica(d, k, pca=pca, restarts=cfg.ica_restarts, seed=cfg.seed)
        decs['ica'] = ica

        def ica_fit(dd, rows):
            return M.fit_ica(dd, k, pca=M.fit_pca(dd, k, rows=rows, seed=cfg.seed), restarts=1, seed=cfg.seed)

        rel['ica'] = {'split_half': V.split_half(d, ica_fit, ica),
                      'bootstrap': V.bootstrap_stability(d, ica_fit, ica, max(5, cfg.n_boot // 2), cfg.seed)}
        log(f"ICA: median restart stability {np.median(ica.extras['stability']):.2f}")

    # ---------------------------------------------------------------- 5. parcels
    if 'parcels' in methods:
        sweep = V.parcel_k_sweep(d, cfg.parcel_ks, embed_k=k, seed=cfg.seed)
        K = int(cfg.n_parcels or sweep['best_k'])
        par = M.fit_parcels(d, K, pca)
        decs['parcels'] = par
        val['parcel_sweep'] = sweep
        ks = list(sweep['ks'])
        ari = float(sweep['split_half_ari'][ks.index(K)]) if K in ks else _parcel_split_half(d, K, k, cfg.seed)
        rel['parcels'] = {'split_half_ari': ari}
        log(f"parcels: K={K} (sweep best {sweep['best_k']}), split-half ARI {rel['parcels']['split_half_ari']:.2f}")

    # ---------------------------------------------------------------- 6. DMD
    if 'dmd' in methods:
        sw = V.dmd_rank_sweep(d, pca, delays=cfg.dmd_delays, tls=cfg.dmd_tls, horizon_s=cfg.dmd_horizon_s)
        r_dmd = int(cfg.dmd_rank or sw['best_rank'])
        val['dmd_sweep'] = sw
        decs['dmd'] = M.fit_dmd(d, pca, r_dmd, cfg.dmd_delays, cfg.dmd_tls, n_boot=cfg.n_boot, seed=cfg.seed)
        val['dmd_epochs'] = {}
        for e in ('pre', 'post'):
            try:
                val['dmd_epochs'][e] = M.fit_dmd(d, pca, r_dmd, cfg.dmd_delays, cfg.dmd_tls, epoch=e)
            except ValueError as ex:
                log(f'DMD {e}: skipped ({ex})')
        log(f"DMD rank {r_dmd} (prediction gain {np.nanmax(sw['gain']):+.4f}; any gain: {sw['any_gain']})")

    # ---------------------------------------------------------------- 7. complex PCA
    if 'cpca' in methods:
        cp = M.fit_cpca(d, pca, k=cfg.cpca_k, band=cfg.cpca_band)
        decs['cpca'] = cp
        val['propagation'] = [dyn.propagation(d, cp, m, seed=cfg.seed) for m in range(min(3, cp.k))]
        log('complex PCA: ' + '; '.join(f"mode {p['mode'] + 1}: {p['model']} {p['speed_um_s']:.2f} um/s "
                                        f"[{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}] R={p['R']:.2f} "
                                        f"standing={p['standing_index']:.2f} ({p['direction']})"
                                        for p in val['propagation']))

    # ---------------------------------------------------------------- 8. screens + flags
    val['screens'], val['flags'] = {}, {}
    cutoff = None
    for name, dec in decs.items():
        qc = V.qc_confounds(d, dec)
        sp = V.spatial_screens(d, dec)
        spec = V.spectral_screens(d, dec, cutoff)
        val['screens'][name] = {'qc': qc, 'spatial': sp, 'spectral': spec}
        val['flags'][name] = V.flag_suspect(dec, qc, sp, rel.get(name))
    val['reliability'] = rel
    log('screens: ' + ', '.join(f'{n}: {sum(bool(f) for f in fl)}/{len(fl)} flagged' for n, fl in val['flags'].items()))

    # ---------------------------------------------------------------- 9. dynamics
    if 'parcels' in decs:
        val['lag_distance'] = dyn.lag_distance(d, decs['parcels'])
        val['onset'] = dyn.onset_spread(d, decs['parcels'])
        val['onset_fit'] = dyn.onset_fit(val['onset'])
        log(f"lag-distance: wave v={val['lag_distance'].get('wave_speed_um_s', np.nan):.2f} um/s "
            f"(R2 {val['lag_distance'].get('wave_r2', np.nan):.2f}) vs diffusion D="
            f"{val['lag_distance'].get('apparent_D_um2_s', np.nan):.0f} um2/s (R2 {val['lag_distance'].get('diff_r2', np.nan):.2f})")

    res = SimpleNamespace(d=d, decs=decs, val=val, cfg=cfg, out=out, log=log.log)
    res.summary = summarize(res)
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
def features(res) -> pd.DataFrame:
    """Per-frame feature table for downstream models (NaN on non-fitted frames)."""
    d = res.d
    t_rel = d.t_s - (d.t_s[d.encounter_frame] if d.encounter_frame is not None else 0)
    df = pd.DataFrame({'frame': np.arange(d.T), 't_s': d.t_s, 't_rel_encounter_s': t_rel,
                       'frame_ok': d.fit_rows, 'epoch': np.where(d.epoch == 0, 'pre', np.where(d.epoch == 1, 'post', 'transition'))})
    for name, dec in res.decs.items():
        if name == 'parcels':
            X = dec.extras['traces_dRR0']
            for i, lab in enumerate(dec.labels):
                df[f'parcel_{lab}'] = X[:, i]
        elif dec.is_complex:
            for i, lab in enumerate(dec.labels):
                df[f'{name}_{i + 1}_amp'] = np.abs(dec.temporal[:, i])
                df[f'{name}_{i + 1}_phase'] = np.angle(dec.temporal[:, i])
        else:
            for i, lab in enumerate(dec.labels):
                df[f'{name}_{lab}'] = dec.temporal[:, i]
    return df


def summarize(res) -> dict:
    d, val, decs = res.d, res.val, res.decs
    s = {'dataset': d.name, 'run': res.cfg.run, 'data': d.summary(), 'config': res.cfg.to_dict(),
         'rank': val['rank']['rank'], 'rank_rule': val['rank']['rule'],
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
         'n_flagged': {n: int(sum(bool(f) for f in fl)) for n, fl in val['flags'].items()}}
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
    return s


def save(res, figures: bool = True):
    out = res.out
    os.makedirs(out, exist_ok=True)
    from g5ht_preproc.io import write_json
    for name, dec in res.decs.items():
        dec.save(os.path.join(out, f'{name}.npz'))
    for e, dm in res.val.get('dmd_epochs', {}).items():
        dm.save(os.path.join(out, f'dmd_{e}.npz'))
    features(res).to_csv(os.path.join(out, 'features.csv'), index=False)
    write_json(os.path.join(out, 'summary.json'), res.summary)
    np.savez_compressed(os.path.join(out, 'voxels.npz'), zyx=res.d.zyx, grid_shape=np.array(res.d.grid_shape),
                        scale=res.d.scale, center=res.d.center, roi=res.d.roi if res.d.roi is not None else np.zeros(0))
    val_small = {k: v for k, v in res.val.items() if k in ('svca', 'null', 'cv', 'epoch_capture', 'rank',
                                                           'parcel_sweep', 'dmd_sweep', 'flags')}
    write_json(os.path.join(out, 'validation.json'), val_small)
    with open(os.path.join(out, 'log.txt'), 'w') as f:
        f.write('\n'.join(res.log) + '\n')
    if res.d.roi is not None:
        from .compare import ap_profile, roi_profile
        for name, dec in res.decs.items():
            roi_profile(res.d, dec).to_csv(os.path.join(out, f'roi_profile_{name}.csv'))
            ap_profile(res.d, dec).to_csv(os.path.join(out, f'ap_profile_{name}.csv'))
    if figures:
        from .report import make_report
        make_report(res)


def load(target: str, run: str = 'default') -> SimpleNamespace:
    """Load a saved run: decompositions, summary and the feature table (no voxel data)."""
    from g5ht_preproc.io import out_dir_from
    out = run_dir(out_dir_from(target), run)
    decs = {}
    for f in sorted(os.listdir(out)):
        if f.endswith('.npz') and f != 'voxels.npz':
            decs[f[:-4]] = M.Decomposition.load(os.path.join(out, f))
    with open(os.path.join(out, 'summary.json')) as fh:
        summary = json.load(fh)
    return SimpleNamespace(decs=decs, summary=summary, features=pd.read_csv(os.path.join(out, 'features.csv')),
                           out=out)
