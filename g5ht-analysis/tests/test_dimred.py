"""Tests for g5ht_dimred on synthetic volumes with known structure (seconds; login-node safe).

    uv run --no-sync python tests/test_dimred.py      (or python -m pytest tests/test_dimred.py)
"""
from __future__ import annotations

import os
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.simplefilter('ignore')

from synthetic_dimred import build  # noqa: E402

from g5ht_dimred import dynamics as Dy  # noqa: E402
from g5ht_dimred import methods as M  # noqa: E402
from g5ht_dimred import validation as V  # noqa: E402
from g5ht_dimred.constants import DimRedConfig  # noqa: E402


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
    from synthetic_dimred import make_source
    from g5ht_dimred.data import from_arrays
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
    from g5ht_dimred import pipeline
    cfg = DimRedConfig(max_rank=12, n_shuffles=3, n_boot=3, ica_restarts=2, parcel_ks=(10, 20, 40))
    d, truth = build(cfg=cfg)
    d.roi = (np.digitize(d.zyx[:, 2], [20, 40]) + 1).astype(int)
    d.roi_names = ['procorpus', 'nerve_ring', 'terminal_bulb']
    out = tempfile.mkdtemp(prefix='g5ht_dimred_')
    res = pipeline.run(d=d, out=out, figures=False, verbose=False)
    for f in ('pca.npz', 'ica.npz', 'parcels.npz', 'dmd.npz', 'cpca.npz', 'features.csv', 'summary.json'):
        assert os.path.exists(os.path.join(out, f)), f
    dec = M.Decomposition.load(os.path.join(out, 'cpca.npz'))
    assert dec.is_complex and dec.k == res.decs['cpca'].k
    assert res.summary['rank'] >= 6


def test_pipeline_without_encounter():
    from synthetic_dimred import make
    from g5ht_dimred import pipeline
    from g5ht_dimred.data import from_arrays
    Y, valid, t, fps, nm, w, _ = make()
    cfg = DimRedConfig(max_rank=10, n_shuffles=2, n_boot=2, ica_restarts=2, parcel_ks=(10, 20))
    d = from_arrays(Y, valid, t, fps, np.ones(len(t), bool), None, nm, w, cfg=cfg)
    res = pipeline.run(d=d, out=None, figures=False, verbose=False)
    assert res.summary['rank'] >= 3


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
