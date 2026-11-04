"""Tests for notebooks/space_info.py on toy kymographs with known structure (a few minutes; login-node safe).

    uv run --no-sync python tests/test_space_info.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'notebooks'))
sys.path.insert(0, HERE)
warnings.simplefilter('ignore')

import space_info as si  # noqa: E402
import spatiotemporal as st  # noqa: E402
from synthetic_spatiotemporal import build, toy  # noqa: E402


def _run(P, n_shift=8, targets=('vel_lp',), gbm=False):
    sep = st.separability(P['K_fluc'])
    return si.worm_run(P, sep, targets=targets, windows=('causal',), n_shift=n_shift, gbm=gbm, log=lambda *a: None)


def test_lag_matrix_layouts():
    s = np.arange(10.0)[:, None] * np.array([1.0, 10.0])[None]
    X = si.lag_matrix(s, 1.0, [0.0, 2.0])
    assert np.isnan(X[0, 1]) and X[5, 0] == 5 and X[5, 1] == 3 and X[5, 2] == 50 and X[5, 3] == 30
    Xl = si.lag_matrix(s, 1.0, [0.0, 2.0], order='lag')
    assert Xl[5, 0] == 5 and Xl[5, 1] == 50 and Xl[5, 2] == 3 and Xl[5, 3] == 30


def test_no_leak_with_gap():
    rng = np.random.default_rng(0)
    T = 1000
    def ar(B):
        z = np.zeros((T, B))
        for t in range(1, T):
            z[t] = 0.97 * z[t - 1] + rng.normal(size=B) * np.sqrt(1 - 0.97 ** 2)
        return z
    y = ar(1)[:, 0]
    X = si.lag_matrix(ar(3), 0.525, si.LAGS['causal'])
    r2 = []
    for train, blk in si.folds(T, 0.525):
        pass
    from kernel_decode import blocked_cv, score
    pred, bid = blocked_cv(X, y, 0.525)
    assert score(pred, bid, y)['r2'] < 0.05


def test_surrogate_keeps_level_relation_and_breaks_behaviour():
    P, truth = toy('extra_place', seed=2)
    W = si.prep_worm(P, st.separability(P['K_fluc']))
    y = P['T']['vel_lp'].to_numpy(float)
    ff = si.fold_features(W, np.ones(len(y), bool), y, si.LAGS['causal'])
    c = ff['c'][:, 0]
    cs = si.shifted_modes(ff, 300, W['dt'], 'surrogate')[:, 0]
    ok = np.isfinite(c) & np.isfinite(W['m0']) & np.isfinite(y)
    r_m0 = np.corrcoef(c[ok], W['m0'][ok])[0, 1]
    r_m0_s = np.corrcoef(cs[ok], W['m0'][ok])[0, 1]
    r_y = abs(np.corrcoef(c[ok], y[ok])[0, 1])
    r_y_s = abs(np.corrcoef(cs[ok], y[ok])[0, 1])
    assert abs(r_m0 - r_m0_s) < 0.15, (r_m0, r_m0_s)        # the level-predicted part is kept by construction; the rest is a random shift
    assert r_y > 0.3 and r_y_s < 0.5 * r_y, (r_y, r_y_s)


def test_toys_give_the_expected_pattern():
    out = {}
    for kind in ('level', 'extra_place', 'two_places'):
        P, _ = toy(kind, seed=1)
        res = _run(P)
        t = res['table'].set_index('model')
        out[kind] = t
    lv = out['level'].loc['mean+modes3']
    assert lv.added_vs_mean <= max(lv.null_surrogate95_vs_mean, 0) + 0.03, lv.added_vs_mean       # nothing to add
    ep = out['extra_place']
    assert ep.loc['mean+modes3', 'added_vs_mean'] > 0.3 and ep.loc['mean+modes3', 'added_vs_mean'] > ep.loc['mean+modes3', 'null_surrogate95_vs_mean']
    assert ep.loc['proj+modes3', 'added_vs_proj'] < 0.05                                      # a fixed weighting suffices
    tp = out['two_places']
    assert tp.loc['mean+modes3', 'added_vs_mean'] > 0.2 and tp.loc['mean+modes3', 'added_vs_mean'] > tp.loc['mean+modes3', 'null_surrogate95_vs_mean']
    assert tp.loc['proj+modes3', 'added_vs_proj'] > 0.1 and tp.loc['proj+modes3', 'added_vs_proj'] > tp.loc['proj+modes3', 'null_surrogate95_vs_proj'], tp[['value', 'added_vs_proj', 'null_surrogate95_vs_proj']]


def test_two_stage_matches_nested_on_extra_place():
    P, _ = toy('extra_place', seed=3)
    res = _run(P)
    t = res['table'].set_index('model')
    ts = res['two_stage']['vel_lp']
    assert abs(ts['added_r2'] - t.loc['mean+modes3', 'added_vs_mean']) < 0.15, (ts['added_r2'], t.loc['mean+modes3', 'added_vs_mean'])
    assert ts['r2_space'] > 0.4


def test_partial_corr_map_finds_the_lag():
    P, truth = toy('extra_place', seed=4)
    res = _run(P)
    pc = res['pcmap']['vel_lp']
    M = np.abs(pc['M'])
    j, i = np.unravel_index(np.nanargmax(M), M.shape)
    assert j == 0 and abs(pc['lags_s'][i] - truth['lag_s']) <= 4.0, (j, pc['lags_s'][i])
    assert M[j, i] > pc['fwer95']


def test_front_gated_synthetic_and_gbm():
    P, _ = build(T=2400, front=True, gated=True, p_rev_gate=0.3, seed=9)
    res = _run(P, targets=('is_reverse',), gbm=True)
    t = res['table']
    r = t[(~t.gbm)].set_index('model')
    assert r.loc['mean+modes3', 'added_vs_mean'] > 0.05 and r.loc['mean+modes3', 'added_vs_mean'] > r.loc['mean+modes3', 'null_surrogate95_vs_mean']
    g = t[t.gbm].set_index('model')
    assert np.isfinite(g.loc['mean+modes3', 'auc']) and g.loc['mean+modes3', 'added_vs_mean'] > 0


def test_power_injection_detected():
    P, _ = toy('level', seed=5)
    preps = {'t': P}; seps = {'t': st.separability(P['K_fluc'])}
    P['group'] = 'g5ht'; P['name'] = 't'
    st.EXCLUDE_FIT_BACKUP = st.EXCLUDE_FIT
    pw = si.inject_power(preps, seps, targets=('vel_lp',), gs=(0.0, 1.0), n_shift=8)
    a0 = pw[pw.g == 0.0].added.iloc[0]; a1 = pw[pw.g == 1.0].added.iloc[0]; n1 = pw[pw.g == 1.0].null_surr95.iloc[0]
    assert a1 > 0.2 and a1 > n1 and a1 > a0 + 0.1, (a0, a1, n1)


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
