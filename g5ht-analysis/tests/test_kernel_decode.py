"""Tests for notebooks/kernel_decode.py (synthetic kymographs with known structure; a few minutes, login-node safe).

    uv run --no-sync python tests/test_kernel_decode.py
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

import kernel_decode as kd  # noqa: E402
import spatiotemporal as st  # noqa: E402
from synthetic_spatiotemporal import build  # noqa: E402


def _ar1(rng, T, B, rho=0.97):
    z = np.zeros((T, B))
    for t in range(1, T):
        z[t] = rho * z[t - 1] + rng.normal(size=B) * np.sqrt(1 - rho ** 2)
    return z


def test_no_leak_with_gap():
    """Autocorrelated noise inputs and target: the 60 s gap keeps held-out R² at or below zero on average."""
    dt = 0.525
    r2 = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        K = _ar1(rng, 1000, 22)
        y = _ar1(rng, 1000, 1)[:, 0]
        P = dict(dt=dt, x=np.arange(22) * 6.5 + 2.0, K_fluc=K)
        X = kd.design_full(P)
        pred, bid = kd.blocked_cv(X, y, dt)
        r2.append(kd.score(pred, bid, y)['r2'])
    assert np.mean(r2) < 0.03, r2


def test_bases_and_kernel_grid():
    x = np.arange(22) * 6.5 + 2.0
    Bx = kd.spatial_basis(x)
    assert Bx.shape == (22, kd.NX) and np.allclose(Bx.sum(0), 1)
    f = kd.temporal_filters(0.525)
    nt = 2 * len(kd.TAU_C_S)
    assert len(f) == nt and all(abs(w.sum() - 1) < 1e-9 for _, w in f)
    assert (f[0][0] < 0).all() and (f[nt // 2][0] > 0).all()
    W = kd.kernel_on_grid(np.ones((kd.NX, nt)), Bx, 0.525)
    assert W.shape == (22, kd.LAG_GRID_S.size) and np.isfinite(W).all()


def test_separable_gives_no_gain():
    """A separable kymograph (one shape × a level): F cannot beat L beyond its paired null, encoding full ≈ rank-1."""
    P, _ = build(front=False, gated=False, seed=3)
    sep = st.separability(P['K_fluc'])
    tab, _ = kd.worm_decode(P, sep, targets=('vel_lp',), n_shift=6, models=('L', 'F', 'PC1', 'PC3'))
    f = tab[tab.model == 'F'].iloc[0]
    assert f.delta_vs_L <= max(f.delta_null95, 0) + 0.03, (f.delta_vs_L, f.delta_null95)
    etab, _ = kd.worm_encode(P, sep, n_shift=4, inputs=('vel_lp',))
    d = etab[(etab.output == 'kymo') & (etab.model == 'full')].iloc[0]
    assert d.delta_vs_rank1 <= max(d.delta_null95, 0) + 0.02, (d.delta_vs_rank1, d.delta_null95)


def test_front_gated_is_detected():
    """Reversals gated by the front position: F and PC3 beat L / PC1 on reversal within worm."""
    P, _ = build(T=2400, front=True, gated=True, p_rev_gate=0.3, seed=9)
    sep = st.separability(P['K_fluc'])
    tab, kern = kd.worm_decode(P, sep, targets=('is_reverse',), n_shift=6, models=('L', 'S', 'F', 'PC1', 'PC3', 'PC3s'))
    t = tab.set_index('model')
    assert t.loc['F', 'delta_vs_L'] > 0.05 and t.loc['F', 'delta_vs_L'] > t.loc['F', 'delta_null95'], t[['value', 'delta_vs_L', 'delta_null95']]
    assert t.loc['PC3', 'value'] > t.loc['PC1', 'value'] + 0.05
    assert t.loc['PC3', 'value'] > t.loc['PC3s', 'value']
    assert kern['is_reverse']['W_F'].shape == (len(P['x']), kd.LAG_GRID_S.size)


def test_encoding_rank_detects_travelling_response():
    """A reversal-evoked bump that travels posterior needs the full kernel; a fixed bump does not."""
    out = {}
    for kind in ('wave', 'fixed'):
        P, _ = build(T=2400, front=False, gated=False, evoked=kind, evoked_amp=2.0, p_rev_base=0.05, seed=11)
        etab, extra = kd.worm_encode(P, st.separability(P['K_fluc']), n_shift=4, inputs=('is_reverse',))
        d = etab[(etab.output == 'kymo') & (etab.model == 'full')].iloc[0]
        out[kind] = (d.delta_vs_rank1, d.delta_null95, d.ev_total)
        assert 'H_is_reverse' in extra['kernels'] and extra['kernels']['H_is_reverse'].shape == (len(P['x']), kd.ENC_LAG_GRID_S.size)
        assert d.ev_total > 0.05, out
    assert out['wave'][0] > out['wave'][1] and out['wave'][0] > 0.02, out
    assert out['fixed'][0] < out['wave'][0], out
    assert out['fixed'][0] / out['fixed'][2] < 0.5 * out['wave'][0] / out['wave'][2], out


def test_scale_sensitivity():
    """Encoding explained variance scales with the square of the signal; ridge predictions are linear in a held-out
    worm's input amplitude (fixed weights); decoding r is scale-free."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 12)); Y = X @ rng.normal(size=(12, 5)) + 0.3 * rng.normal(size=(300, 5))
    p1 = kd.ridge_multi(X[:200], Y[:200], X[200:], [1.0])[0]
    p10 = kd.ridge_multi(X[:200], Y[:200], 10 * X[200:], [1.0])[0]
    coef, b0 = kd.ridge_coef(X[:200], Y[:200], 1.0)
    assert np.allclose(p1, b0 + X[200:] @ coef, atol=1e-8)
    assert np.allclose(p10 - b0, 10 * (p1 - b0), atol=1e-8)
    bid = np.r_[np.full(50, 0), np.full(50, 1)]
    s1 = kd.score_multi(p1[None], bid, Y[200:])
    s10 = kd.score_multi(10 * p1[None], bid, 10 * Y[200:])
    assert abs(s10['ev_total'] - 100 * s1['ev_total']) < 1e-6 * max(1, s10['ev_total'])
    P, _ = build(front=True, gated=True, seed=9)
    P10 = dict(P, K_fluc=10 * P['K_fluc'], Ks_fluc=10 * P['Ks_fluc'], K_abs=10 * P['K_abs'], Ks_abs=10 * P['Ks_abs'])
    y = P['T']['vel_lp'].to_numpy()
    a = kd.score(*kd.blocked_cv(kd.design_full(P), y, P['dt']), y)
    b = kd.score(*kd.blocked_cv(kd.design_full(P10), y, P['dt']), y)
    assert abs(a['r'] - b['r']) < 1e-6 and abs(a['sd_expl'] - b['sd_expl']) < 1e-6


def test_rank1_never_beats_full_in_sample():
    rng = np.random.default_rng(1)
    nt = 2 * len(kd.TAU_C_S)
    X = rng.normal(size=(400, kd.NX * nt)); y = X @ rng.normal(size=X.shape[1]) + rng.normal(size=400)
    pf = kd.ridge_multi(X, y, X, [1.0])[0]
    p1, uv = kd.fit_rank1(X, y, X, (kd.NX, nt), [1.0])
    sse_f, sse_1 = np.sum((y - pf) ** 2), np.sum((y - p1[0]) ** 2)
    assert sse_1 >= sse_f - 1e-6, (sse_1, sse_f)
    assert uv[0][0].shape == (kd.NX,) and uv[0][1].shape == (nt,)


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
