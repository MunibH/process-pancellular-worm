"""Tests for g5ht_analysis.dimred on synthetic volumes with known structure (seconds; login-node safe).
Ported from g5ht-analysis/tests/test_dimred.py (imports rewired)."""
from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np

warnings.simplefilter('ignore')

from g5ht_analysis.testing.synthetic_dimred import build  # noqa: E402
from g5ht_analysis.dimred import dynamics as Dy  # noqa: E402
from g5ht_analysis.dimred import methods as M  # noqa: E402
from g5ht_analysis.dimred import validation as V  # noqa: E402
from g5ht_analysis.dimred.constants import DimRedConfig  # noqa: E402


def _map(d, truth, name):
    return truth['comps'][name][0][tuple(d.zyx.T)]


def test_svca_rank():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none'))
    s = V.svca(d, 20)
    assert 5 <= s['n_reliable'] <= 9, s['n_reliable']        # truth: step + pre_osc + wave(2) + 3 sources = 7 (pre_osc weak)
    noise_only = V.svca(build(cfg=DimRedConfig(), noise=0.3, pre_amp=0, pre_gain=0)[0], 20, epoch='pre')
    assert noise_only['n_reliable'] <= 2


def test_pca_ica_recover_sources():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none'))
    p = M.fit_pca(d, 7)
    ica = M.fit_ica(d, 7, pca=p, restarts=3)
    for nm in ('src1', 'src2', 'src3'):
        m = _map(d, truth, nm)
        best = max(abs(np.corrcoef(m, ica.spatial(d)[i])[0, 1]) for i in range(ica.k))
        assert best > 0.9, (nm, best)


def test_union_captures_pre_without_hurting_post():
    cfg = DimRedConfig(epoch_weighting='none')
    d, truth = build(cfg=cfg, pre_gain=0.15, pre_amp=0.5)
    sp, so = V.svca(d, 20, epoch='pre'), V.svca(d, 20, epoch='post')
    d.epoch_ranks = {'pre': sp['n_reliable'], 'post': so['n_reliable']}
    none = M.fit_pca(d, 7, weighting='none')
    union = M.fit_pca(d, 40, weighting='union')
    ev = M.fit_pca(d, 7, weighting='equal_variance')
    assert union.ve_epoch['pre']['total'] > none.ve_epoch['pre']['total'] + 0.01
    assert union.ve_epoch['post']['total'] > none.ve_epoch['post']['total'] - 0.01
    assert ev.ve_epoch['post']['total'] < none.ve_epoch['post']['total'] - 0.03    # the trade-off union avoids


def test_dmd_frequency_and_rank():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none'))
    p = M.fit_pca(d, 15)
    sw = V.dmd_rank_sweep(d, p)
    assert sw['any_gain'] and 2 <= sw['best_rank'] <= 6
    dm = M.fit_dmd(d, p, sw['best_rank'], epoch='post')
    f = dm.extras['freq_hz']
    assert np.min(np.abs(f - truth['wave_hz'])) < 0.05 * truth['wave_hz']


def test_cpca_propagation_speed_and_direction():
    for speed in (3.0, -5.0):
        d, truth = build(cfg=DimRedConfig(epoch_weighting='none'), speed_um_s=speed)
        p = M.fit_pca(d, 10)
        cp = M.fit_cpca(d, p, k=2, band=(0.02, 0.2))
        pr = Dy.propagation(d, cp, 0, n_boot=30)
        assert abs(pr['speed_um_s'] - speed) < 0.1 * abs(speed), (speed, pr['speed_um_s'])
        assert pr['ci95'][0] <= speed <= pr['ci95'][1] or abs(pr['speed_um_s'] - speed) < 0.05 * abs(speed)


def test_cpca_detects_central_source():
    from g5ht_analysis.testing.synthetic_dimred import make_source
    from g5ht_analysis.dimred.data import from_arrays
    Y, valid, t, fps, nm, w = make_source(x0=40, speed_um_s=4.0)
    d = from_arrays(Y, valid, t, fps, np.ones(len(t), bool), None, nm, w,
                    cfg=DimRedConfig(epoch_weighting='none'), voxel_um=(1.08, 1.08, 1.08))
    p = M.fit_pca(d, 6)
    cp = M.fit_cpca(d, p, k=2, band=(0.02, 0.2))
    pr = Dy.propagation(d, cp, 0, n_boot=20)
    assert pr['model'] == 'source', pr['model']
    assert abs(pr['source_ap_um'] - (d.ap_um.min() + 40 * 1.08)) < 6, pr['source_ap_um']
    assert abs(pr['speed_um_s'] - 4.0) < 0.6, pr['speed_um_s']


def test_parcels_and_lag_distance():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none'))
    p = M.fit_pca(d, 8)
    sw = V.parcel_k_sweep(d, [5, 10, 20, 40, 80], embed_k=8)
    assert 10 <= sw['best_k'] <= 80
    par = M.fit_parcels(d, sw['best_k'], p)
    assert par.extras['labels'].max() + 1 == par.k and np.isfinite(par.extras['traces_dRR0'][d.fit_rows]).all()
    # parcels respect sources: the voxels of a source mostly share one parcel
    m = _map(d, truth, 'src1') > 0.6
    lab = par.extras['labels'][m]
    assert np.bincount(lab).max() / lab.size > 0.6
    ld = Dy.lag_distance(d, par)
    assert abs(ld['wave_speed_um_s'] - truth['speed_um_s']) < 0.2 * truth['speed_um_s'] and ld['wave_r2'] > ld['diff_r2']


def test_reliability_flags_noise_components():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none'))
    p = M.fit_pca(d, 12)
    sh = V.split_half(d, lambda dd, rows: M.fit_pca(dd, 12, rows=rows), p)
    assert np.median(sh['spatial_r'][:4]) > 0.8          # strong components reproduce
    assert np.median(sh['spatial_r'][9:]) < 0.5           # noise components do not


def test_pipeline_end_to_end_and_reload():
    from g5ht_analysis.dimred import pipeline
    cfg = DimRedConfig(max_rank=12, n_shuffles=3, n_boot=3, ica_restarts=2, parcel_ks=(10, 20, 40), nmf_ks=(3, 4),
                       nmf_restarts=1, coding_null=20, smooth_um=0.0)
    d, truth = build(cfg=cfg)
    d.roi = (np.digitize(d.zyx[:, 2], [20, 40]) + 1).astype(int)
    d.roi_names = ['procorpus', 'nerve_ring', 'terminal_bulb']
    out = tempfile.mkdtemp(prefix='g5ht_dimred_')
    res = pipeline.run(d=d, out=out, figures=False, verbose=False)
    for f in ('all/pca.npz', 'all/ica.npz', 'all/nmf.npz', 'all/parcels.npz', 'all/dmd.npz', 'all/cpca.npz',
              'all/coding.npz', 'all/global.npz', 'all/residual/pca.npz', 'post/pca.npz', 'pre/pca.npz',
              'peri/pca.npz', 'features.csv', 'features_long.csv', 'rois.csv', 'summary.json', 'components.h5'):
        assert os.path.exists(os.path.join(out, f)), f
    dec = M.Decomposition.load(os.path.join(out, 'all', 'cpca.npz'))
    assert dec.is_complex and dec.k == res.decs['cpca'].k
    assert res.summary['rank'] >= 6
    assert set(res.results) == {'all', 'peri', 'pre', 'post'}
    assert 'dmd' not in res.results['pre'].decs             # light windows skip DMD / cPCA
    # reload: per window + HDF5
    from g5ht_analysis.dimred.export import load_h5
    h = load_h5(os.path.join(out, 'components.h5'))
    assert 'all' in h['windows'] and 'pca' in h['windows']['all'] and 'residual' in h['windows']['all']
    sp = h['windows']['all']['pca']['spatial']
    assert sp.shape[1:] == tuple(d.grid_shape) and sp.shape[0] == res.decs['pca'].k
    assert h['windows']['all']['parcels']['labels_volume'].shape == tuple(d.grid_shape)
    assert h['windows']['all']['coding']['spatial'].shape[0] == 3
    import pandas as pd
    fl = pd.read_csv(os.path.join(out, 'features_long.csv'))
    assert {'window', 'variant', 'method', 'component', 'value'} <= set(fl.columns)
    assert set(fl['window']) == {'all', 'peri', 'pre', 'post'} and 'residual' in set(fl['variant'])
    wide = pd.read_csv(os.path.join(out, 'features.csv'))
    assert 'coding_post' in wide.columns and 'global_dRR0' in wide.columns and 'post_pca_PC1' in wide.columns


def test_pipeline_without_encounter():
    from g5ht_analysis.testing.synthetic_dimred import make
    from g5ht_analysis.dimred import pipeline
    from g5ht_analysis.dimred.data import from_arrays
    Y, valid, t, fps, nm, w, _ = make()
    cfg = DimRedConfig(max_rank=10, n_shuffles=2, n_boot=2, ica_restarts=2, parcel_ks=(10, 20), nmf_ks=(3,),
                       nmf_restarts=1, smooth_um=0.0, remove_global=False)
    d = from_arrays(Y, valid, t, fps, np.ones(len(t), bool), None, nm, w, cfg=cfg)
    res = pipeline.run(d=d, out=None, figures=False, verbose=False)
    assert res.summary['rank'] >= 3 and list(res.results) == ['all']


def test_short_pre_epoch_does_not_inflate_rank():
    """A 60-s pre-encounter epoch must not add tens of noise dimensions to the union PCA."""
    from g5ht_analysis.dimred import pipeline
    cfg = DimRedConfig(max_rank=30, n_shuffles=3, n_boot=2, ica_restarts=1, smooth_um=0.0)
    d, truth = build(cfg=cfg, T=900, encounter=120, pre_amp=0.0)   # 60 s pre, nothing specific to it
    res = pipeline.run_window(d, cfg, ('pca',), lambda m: None)
    er = res.val['epoch_rank']['pre']
    assert not er['trusted'] and er['rank'] <= 12, er
    assert res.summary['rank'] <= 12, res.summary['rank']


def test_smoothing_improves_reproducibility_and_sweep_picks_it():
    from g5ht_analysis.testing.synthetic_dimred import make
    from g5ht_analysis.dimred.data import from_arrays
    Y, valid, t, fps, nm, w, truth = make(noise=0.8)
    inputs = dict(Y4=Y, valid=valid, t_s=t, fps=fps, frame_ok=np.ones(len(t), bool), encounter_frame=truth['encounter'],
                  noise_map=nm, weight_map=w, voxel_um=(1.08, 1.08, 1.08), lowpass_hz=None)
    cfg = DimRedConfig(epoch_weighting='none', max_rank=10, scale_sweep=(0.0, 2.16))
    sw = V.scale_sweep(inputs, cfg, verbose=False, n_top=5, parcel_k=10)
    assert sw['split_half_r_top'][1] > sw['split_half_r_top'][0], sw['split_half_r_top']
    assert sw['chosen_sigma_um'] == 2.16
    d2 = from_arrays(cfg=cfg, smooth_um=2.16, **inputs)
    assert d2.pool != (1, 1, 1) and d2.V < valid.sum()
    assert np.isfinite(d2.noise_sigma).all() and (d2.noise_sigma > 0).all()


def test_coding_directions_recover_step_region():
    from g5ht_analysis.dimred.encounter import coding_directions
    # long windows so the synthetic slow random sources average out of the window means
    cfg = DimRedConfig(epoch_weighting='none', coding_null=30, post_onset_s=(0.0, 150.0), pre_window_s=(-30.0, 0.0),
                       baseline_s=(-280.0, -30.0), smooth_um=0.0)
    d, truth = build(cfg=cfg, T=1600, encounter=600, pre_amp=0.0)
    cd = coding_directions(d, cfg)
    assert cd is not None and cd.k == 3
    step_map = _map(d, truth, 'step')
    r_post = abs(np.corrcoef(step_map, cd.extras['diff_dRR0'][1])[0, 1])
    assert r_post > 0.85, r_post
    assert cd.extras['p_null'][1] < 0.05                      # post onset differs from baseline
    assert cd.extras['split_half_r'][1] > 0.8
    tc = cd.temporal[:, 1]
    assert np.nanmean(tc[truth['encounter'] + 20:]) > np.nanmean(tc[:truth['encounter'] - 60]) + 1


def test_nmf_recovers_sources():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none', smooth_um=0.0))
    nmf = M.fit_nmf(d, 6, restarts=2)
    assert (nmf.spatial(d) >= -1e-6).all()
    tc = nmf.temporal[d.fit_rows]
    assert np.nanmin(tc) >= -1e-6
    for nm in ('src1', 'src2', 'src3'):
        m = _map(d, truth, nm)
        best = max(abs(np.corrcoef(m, nmf.spatial(d)[i])[0, 1]) for i in range(nmf.k))
        assert best > 0.85, (nm, best)
    sw = V.nmf_k_sweep(d, (3, 6), restarts=1)
    assert sw['best_k'] in (3, 6)


def test_global_residual_removes_global_signal():
    d, truth = build(cfg=DimRedConfig(epoch_weighting='none', smooth_um=0.0))
    g = M.global_component(d)
    assert g.k == 1 and np.isfinite(g.extras['trace_dRR0'][d.fit_rows]).all()
    step_t = truth['comps']['step'][1]
    r = np.corrcoef(g.extras['trace_dRR0'][d.fit_rows], step_t[d.fit_rows])[0, 1]
    assert r > 0.9, r
    dr = M.remove_global(d, g)
    g2 = M.global_component(dr)
    assert abs(np.nanstd(g2.extras['trace_dRR0'])) < 0.2 * np.nanstd(g.extras['trace_dRR0'])


def test_restrict_rows_and_windows():
    from g5ht_analysis.dimred.data import restrict_rows, window_rows
    d, truth = build(cfg=DimRedConfig(smooth_um=0.0))
    rows = window_rows(d.T, d.fit_rows, d.encounter_frame, d.fps, 'peri', d.cfg)
    e = restrict_rows(d, rows, window='peri')
    assert e.fit_rows.sum() == rows.sum() and np.isnan(e.Y[~rows]).all()
    assert e.time_block[~rows].max() == -1 and np.isfinite(e.center).all()


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f'PASS {fn.__name__}', flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f'FAIL {fn.__name__}: {type(e).__name__}: {e}')
            traceback.print_exc()
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)


def test_posture_verdict_components():
    from g5ht_analysis.dimred.posture_verdict import component_verdicts, _pool_to_grid
    rng = np.random.default_rng(0)
    Z, H, W = 6, 10, 20
    z = np.zeros((Z, H, W), np.float32)
    z[:, :, 12:] = 2.0                      # posterior half: strong excess
    z[:, :, :8] = -1.0                      # anterior: below the control model
    pooled = _pool_to_grid(z, (3, 5, 10))
    assert pooled.shape == (3, 5, 10) and abs(pooled[0, 0, 8] - 2.0) < 1e-6
    zyx = np.array([(k, i, j) for k in range(3) for i in range(5) for j in range(10)])
    V = len(zyx)
    spatial = np.zeros((3, V))
    spatial[0, zyx[:, 2] >= 6] = 1.0        # posterior footprint -> candidate biology
    spatial[1, zyx[:, 2] < 4] = 1.0         # anterior footprint -> artifact
    spatial[2] = rng.random(V)              # mixed
    excess = {'z': z, 'pta_excess_ap': np.array([]), 'ap_norm': np.array([])}
    v = component_verdicts(spatial, zyx, (3, 5, 10), excess, flags_posture=[['pc1'], ['pc1'], []])
    assert v[0]['verdict'] == 'candidate biology' and v[1]['verdict'] == 'consistent with artifact'
    assert v[2]['verdict'] == 'not posture-coupled'
