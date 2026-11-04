"""Parity of the ported behaviour modules with the originals in g5ht-analysis/notebooks (random input)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

OLD = os.path.join(os.path.dirname(__file__), '..', '..', 'g5ht-analysis', 'notebooks')


@pytest.fixture(scope='module')
def old():
    if not os.path.isdir(OLD):
        pytest.skip('old g5ht-analysis checkout not available')
    sys.path.insert(0, os.path.abspath(OLD))
    import norm_decode as nd_old
    import signal_behavior as sb_old
    yield nd_old, sb_old
    sys.path.remove(os.path.abspath(OLD))


def _traces(T=900, dt=0.525, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) * dt
    S = 0.2 * np.sin(2 * np.pi * t / 120) + 0.05 * rng.standard_normal(T) + 1.0
    v = 0.01 * np.sin(2 * np.pi * t / 40) + 0.004 * rng.standard_normal(T)
    S[100:103] = np.nan
    v[300:330] = np.nan
    return pd.DataFrame({'t_s': t, 'global_zmip': S, 'velocity': v, 'speed': np.abs(v)})


def test_prepare_matches_old(old):
    nd_old, sb_old = old
    from g5ht_analysis.behavior import signal_behavior as sb
    tr = _traces()
    a = sb_old.prepare(tr, t_enc=60.0, **nd_old.PREP)
    b = sb.prepare(tr, t_enc=60.0, **nd_old.PREP)
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        np.testing.assert_allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True, rtol=1e-10, atol=1e-12)
    assert a.attrs == b.attrs


def test_lowpass_leaky_lag_metrics_match_old(old):
    nd_old, _ = old
    from g5ht_analysis.behavior import normalization as nd
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    x[50:53] = np.nan
    x[200:240] = np.nan
    np.testing.assert_allclose(nd_old.lowpass(x, 0.525, 0.2), nd.lowpass(x, 0.525, 0.2), equal_nan=True)
    np.testing.assert_allclose(nd_old.leaky_integral(x, 0.525, 30.0), nd.leaky_integral(x, 0.525, 30.0), equal_nan=True)
    D = pd.DataFrame({'S_s': x, 'dS': np.gradient(x)})
    np.testing.assert_allclose(nd_old.lag_design(D, 0.525), nd.lag_design(D, 0.525), equal_nan=True)
    y = rng.standard_normal(500)
    p = y + 0.5 * rng.standard_normal(500)
    assert nd_old.metrics('vel_lp', y, p) == nd.metrics('vel_lp', y, p)
    yb = (y > 0).astype(float)
    assert nd_old.metrics('is_reverse', yb, p) == pytest.approx(nd.metrics('is_reverse', yb, p))


def test_add_behaviour_columns_matches_old(old):
    nd_old, sb_old = old
    from g5ht_analysis.behavior import normalization as nd
    tr = _traces(seed=2)
    D0 = sb_old.prepare(tr, t_enc=60.0, **nd_old.PREP)
    head = np.sin(np.arange(len(D0)) / 5.0)
    A = D0[list(nd_old.D_COLS)].copy()
    B = D0[list(nd.D_COLS)].copy()
    nd_old.add_behaviour_columns(A, D0.attrs['dt'], head)
    nd.add_behaviour_columns(B, D0.attrs['dt'], head)
    new = ['pumping', 'pump_lp', 'pump_lp_int']               # v2 only (pumping); NaN without a pumps.csv
    assert list(A.columns) == [c for c in B.columns if c not in new]
    for c in A.columns:
        np.testing.assert_allclose(A[c].to_numpy(float), B[c].to_numpy(float), equal_nan=True)
    assert all(B[c].isna().all() for c in new)


def _worms(pump_worms=('w1',), T=400):
    """Synthetic g5ht / gfp worms; only ``pump_worms`` have a pumping trace."""
    from g5ht_analysis.behavior import normalization as nd
    from g5ht_analysis.behavior import signal_behavior as sb
    worms = {}
    for i, (n, g) in enumerate([('w1', 'g5ht'), ('w2', 'g5ht'), ('w3', 'g5ht'), ('c1', 'gfp'), ('c2', 'gfp')]):
        D = sb.prepare(_traces(T=T, seed=10 + i), t_enc=30.0, **nd.PREP)
        rng = np.random.default_rng(i)
        pump = np.clip(2 + np.sin(np.arange(len(D)) / 40) + 0.3 * rng.standard_normal(len(D)), 0, None) \
            if n in pump_worms else None
        nd.add_behaviour_columns(D, D.attrs['dt'], np.sin(np.arange(len(D)) / 5.0), pumping=pump)
        worms[n] = dict(name=n, group=g, path='', dt=D.attrs['dt'], t_enc=30.0, D=D,
                        kymo=rng.standard_normal((len(D), 20)), angles=np.zeros((len(D), 100)),
                        null_region=np.full(len(D), np.nan), frame_ok=np.ones(len(D), bool))
    return worms


def test_pumping_columns():
    from g5ht_analysis.behavior import normalization as nd
    W = _worms()
    D = W['w1']['D']
    assert 'pump_lp' in nd.BEHAVIOUR_VARS and 'pump_lp' not in nd.DEC_VARS
    assert np.isfinite(D['pump_lp']).all() and np.isfinite(D['pump_lp_int']).all()
    assert W['w2']['D']['pump_lp'].isna().all()


def test_load_worm_without_pumping_key(tmp_path):
    """Caches built before pumping existed load with NaN pumping."""
    from g5ht_analysis.common import prepare as pr
    D = _worms()['w2']['D']
    np.savez_compressed(tmp_path / 'w2.npz', name='w2', group='g5ht', path='', dt=D.attrs['dt'], t_enc=30.0,
                        kymo=np.zeros((len(D), 3)), angles=np.zeros((len(D), 3)), null_region=np.zeros(len(D)),
                        head_curv=np.zeros(len(D)), frame_ok=np.ones(len(D), bool),
                        **{f'D_{c}': D[c].to_numpy(float) for c in pr.D_COLS})
    W = pr.load_worm('w2', str(tmp_path))
    assert W['D']['pump_lp'].isna().all() and W['pump_source'] == 'none'


def test_pumping_readouts_with_partial_coverage():
    """Correlation / phase readouts run when only one worm has pumping (and no control does)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from g5ht_analysis.behavior import velocity_coupling as vc
    W = _worms()
    vt = vc.variable_correlations(W, n_shift=5)
    assert set(vt[vt['var'] == 'pump_lp'].worm) == {'w1'}
    cur = vc.variable_curves(W)
    vc.variable_curves_figure(cur, 'tau')
    vc.variable_hexbin_figure(W)
    fig, stats = vc.cycle_tuning_vars(W, n_shuffle=5)
    assert 'pump_lp' in stats['g5ht'].index and 'pump_lp' not in stats['gfp'].index
    vc.phase_plane_vars(W)
    plt.close('all')


def test_registry_matches_old(old):
    nd_old, _ = old
    from g5ht_analysis.behavior import normalization as nd
    assert nd.ALL == nd_old.ALL
    assert nd.SENSOR == nd_old.SENSOR and nd.CONTROL == nd_old.CONTROL
    assert nd.PREP == nd_old.PREP and nd.METHODS == nd_old.METHODS
    np.testing.assert_array_equal(nd.DEC_LAGS_S, nd_old.DEC_LAGS_S)


def test_norm_table_and_run_method_smoke():
    """normalise_all / lag_design / choose_hp run end to end on synthetic worms (tiny null)."""
    from g5ht_analysis.behavior import normalization as nd
    worms = {}
    for i, (n, g) in enumerate([('w1', 'g5ht'), ('w2', 'g5ht'), ('w3', 'g5ht'), ('c1', 'gfp'), ('c2', 'gfp'), ('c3', 'gfp')]):
        tr = _traces(T=400, seed=10 + i)
        from g5ht_analysis.behavior import signal_behavior as sb
        D = sb.prepare(tr, t_enc=30.0, **nd.PREP)
        nd.add_behaviour_columns(D, D.attrs['dt'], None)
        worms[n] = dict(name=n, group=g, path='', dt=D.attrs['dt'], t_enc=30.0, D=D,
                        kymo=np.random.default_rng(i).standard_normal((len(D), 20)), angles=np.zeros((len(D), 100)),
                        null_region=np.full(len(D), np.nan), frame_ok=np.ones(len(D), bool))
    st = nd.worm_stats(worms)
    assert set(st.index) == set(worms)
    for m in nd.METHODS:
        nd.norm_table(st, m)
    rows, preds, kernels = nd.run_method(worms, 'z_pooled', 'vel_int', n_shift=5, n_boot=2)
    res = pd.DataFrame(rows)
    assert {'r2', 'r', 'null_95_r'} <= set(res.columns) and len(res) > 0
    assert nd.summary_table(res).shape[0] > 0
    assert set(nd.acorr_table(worms).columns) == {'S (s)', 'velocity (s)', 'vel_int (s)'}
