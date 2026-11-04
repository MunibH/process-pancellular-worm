"""Tests for g5ht_analysis.pde.neural_pde: the masked Laplacian eigenbasis and the exact exponential integrator against
analytic / reference solutions, and a synthetic round trip with known D, k and sources (CPU, a few minutes,
login-node safe).

    uv run --no-sync python -m pytest tests/test_neural_pde.py      (torch on CPU; a few minutes)
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np

warnings.simplefilter('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '2')

from g5ht_analysis.pde import neural_pde as npde  # noqa: E402
from g5ht_analysis.testing.synthetic_flow import support  # noqa: E402

DX, DT = 2.16, 0.525


def _torch():
    return npde._torch()


def _rect(h=40, w=80):
    return np.ones((h, w), bool)


def test_laplacian_spectrum_and_mass():
    """λ ∈ [−8/dx², 0], exactly one zero eigenvalue on a connected domain, and the exact step conserves mass at k = 0."""
    dom = npde._largest_component(support(66, 166)[::2, ::2])
    eig = npde.laplacian_eig(dom, DX)
    lam = eig['lam']
    assert lam.max() <= 1e-5 and lam.min() >= -8 / DX ** 2 - 1e-3, (lam.min(), lam.max())
    assert (np.abs(lam) < 1e-4).sum() == 1
    spec = npde.Spectral(eig, 'cpu')
    torch = _torch()
    m = npde.build_model(spec, 10, DT, 'lowrank', D_fixed=150.0, k_fixed=1e-4)
    with torch.no_grad():
        m.log_k.fill_(-30.0)                       # k → 0
        c = torch.zeros(1, spec.N)
        c[0, spec.N // 2] = 1.0
        mass0 = float(c.sum())
        for _ in range(20):
            c = m.step(c)
        assert abs(float(c.sum()) - mass0) < 1e-4 * mass0, float(c.sum())
        assert float(c.min()) > -1e-5


def test_point_source_analytic():
    """Free diffusion of a delta on a rectangle matches 1/(4πDt)·exp(−r²/4Dt) far from the edges."""
    h, w, dx = 60, 100, 1.0
    eig = npde.laplacian_eig(_rect(h, w), dx)
    spec = npde.Spectral(eig, 'cpu')
    torch = _torch()
    D, dt = 5.0, 0.5
    m = npde.build_model(spec, 10, dt, 'lowrank', D_fixed=D, k_fixed=1e-4)
    with torch.no_grad():
        m.log_k.fill_(-30.0)
        c = torch.zeros(1, spec.N)
        yy, xx = np.mgrid[0:h, 0:w]
        c0 = np.exp(-((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (4 * D * 1.0))        # the analytic field at t = 1 s
        c0 /= c0.sum()
        c[0] = torch.as_tensor(spec.gather(c0).astype(np.float32))
        for _ in range(8):                                                            # → t = 5 s
            c = m.step(c)
        num = spec.image(c[0].numpy())
    t = 5.0
    ana = np.exp(-((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (4 * D * t)) / (4 * np.pi * D * t)
    inner = (np.abs(yy - h / 2) < 15) & (np.abs(xx - w / 2) < 15)
    rel = np.linalg.norm((num - ana)[inner]) / np.linalg.norm(ana[inner])
    assert rel < 2e-2, rel


def test_matches_adi_solver():
    """One Gaussian source with uptake: the exact step agrees with the ADI Strang solver of diffusion_utils (20 substeps)."""
    from g5ht_analysis.legacy import diffusion_utils as du   # the 2-D ADI reference solver (legacy, verbatim)
    h, w, dx, dt = 30, 50, 1.0, 0.5
    D, k = 20.0, 0.05
    src = dict(xs=25.0, ys=15.0, q0=5.0, sigma_s=3.0, t_on=0.0, tau_on=1.0, tau_off=20.0)
    nsub = 20
    solver = du.ReactionDiffusionSolver2D(h, w, dx, dx, dt / nsub)
    ref = solver.simulate(D, k, [src], n_steps=nsub * 12, save_every=nsub)        # frames 0 … 11 (frame f at t = f dt)
    eig = npde.laplacian_eig(_rect(h, w), dx)
    spec = npde.Spectral(eig, 'cpu')
    torch = _torch()
    m = npde.build_model(spec, 12, dt, 'lowrank', D_fixed=D, k_fixed=k)
    sm = solver.source_model
    with torch.no_grad():
        c = torch.zeros(1, spec.N)
        errs = []
        for f in range(1, 12):
            # the exact step takes a frame-constant source: use the mean of the source over the frame
            S = np.mean([sm.evaluate((f - 1) * dt + i * dt / nsub, [src]) for i in range(nsub)], 0)
            c = m.step(c, torch.as_tensor(spec.gather(S).astype(np.float32))[None])
            r = spec.gather(ref[f].astype(np.float32))
            errs.append(np.linalg.norm(c[0].numpy() - r) / max(np.linalg.norm(r), 1e-9))
    assert max(errs[4:]) < 2e-2, errs            # frames 1–3: onset transient of the frame-constant source


def _synthetic_truth(seed=0, T=600, D=100.0, k=0.01, noise=0.05):
    dom = npde._largest_component(support(66, 166)[::2, ::2])
    eig = npde.laplacian_eig(dom, DX)
    spec = npde.Spectral(eig, 'cpu')
    torch = _torch()
    rng = np.random.default_rng(seed)
    H, W = dom.shape
    yy, xx = np.mgrid[0:H, 0:W]
    blobs = [np.exp(-0.5 * (((yy - 16) / 2.5) ** 2 + ((xx - 50) / 2.5) ** 2)), np.exp(-0.5 * (((yy - 18) / 2.5) ** 2 + ((xx - 30) / 2.5) ** 2))]
    t = np.arange(T) * DT
    pulses = [np.zeros(T, np.float32), np.zeros(T, np.float32)]
    for j, times in enumerate(([30, 80, 140], [55, 110, 170])):
        for tp in times:
            pulses[j] += 0.4 * np.exp(-0.5 * ((t - tp) / 2.5) ** 2)
    m = npde.build_model(spec, T, DT / 4, 'lowrank', D_fixed=D, k_fixed=k)
    C = np.zeros((T, spec.N), np.float32)
    with torch.no_grad():
        c = torch.zeros(1, spec.N)
        for f in range(1, T):
            r = sum(pulses[j][f - 1] * spec.gather(blobs[j]) for j in range(2)).astype(np.float32)
            rt = torch.as_tensor(r)[None]
            for _ in range(4):
                c = m.step(c, rt)
            C[f] = c[0].numpy()
    S = spec.image(C) + rng.normal(0, noise, (T, H, W)).astype(np.float32)
    S[:, ~dom] = np.nan
    ok = np.ones(T, bool)
    er = npde.ndimage.binary_erosion(dom, iterations=1)
    w = np.where(er, 1.0, 0.0).astype(np.float32)
    inp = dict(worm='syn', signal='syn', base='syn', S=S, ok=ok, dt=DT, enc=None, T=T, H=H, W=W, dx=DX, bin=2, dom=dom, er=er, w=w,
               sigma_map=np.full((H, W), noise, np.float32), noise=noise, b=np.zeros((H, W), np.float32), rois={}, D=None,
               t=t, support=dom, seed=seed)
    return inp, eig, dict(D=D, k=k, C=C)


def test_windows_and_folds():
    T = 1200
    fs = npde.folds(T)
    assert len(fs) == npde.N_FOLDS
    for tr, te in fs:
        assert not (tr & te).any()
        assert te.sum() in (npde.BLOCK, T - (npde.N_FOLDS - 1) * npde.BLOCK)
        g = np.flatnonzero(te)
        assert not tr[max(g[0] - npde.GAP, 0):g[0]].any()
    ok = np.ones(T, bool)
    ok[100:110] = False
    s = npde.make_windows(ok, fs[0][0])
    assert s.size > 50 and not np.isin(s, np.arange(100, 110)).any()
    assert all(fs[0][0][x:x + npde.WIN_L + 1].all() for x in s)


def test_roundtrip_lowrank():
    """A two-source truth with D = 100, k = 0.01 on a worm-like domain: the low-rank fit recovers D and k and beats the
    decay-only model out of sample."""
    inp, eig, truth = _synthetic_truth()
    ctx = npde.Ctx(inp, 'cpu', eig=eig)
    t0 = time.time()
    folds = npde.folds(inp['T'], 2, 200, 10)
    train, test = folds[1]
    res, model = npde.fit(ctx, 'lowrank', train, rank=2, steps=1500, log=None)
    sc = npde.score(ctx, model, test, train, horizons=(5, 10), n_boot=50)
    res0, m0 = npde.fit(ctx, 'decay', train, steps=200, log=None)
    sc0 = npde.score(ctx, m0, test, train, horizons=(5, 10), n_boot=50)
    D, k = res['params']['D'], res['params']['k']
    print(f'  round trip: D {D:.1f} (true {truth["D"]}), k {k:.4f} (true {truth["k"]}), R0 R²(h=10) {sc["R0"][10]["r2"]:.3f} '
          f'vs decay {sc0["R0"][10]["r2"]:.3f}, Rt {sc["Rt"][10]["r2"]:.3f}  [{time.time() - t0:.0f}s]')
    # the free (D, k) of a model with a free source sits on a ridge (a source can compensate a wrong k inside a window):
    # order of magnitude only; the held-out profile (test_profile_minimum) is the identification test
    assert truth['D'] / 2.5 < D < truth['D'] * 2.5, D
    assert truth['k'] / 4 < k < truth['k'] * 4, k
    assert sc['R0'][10]['r2'] > sc0['R0'][10]['r2'] + 0.05
    assert sc['R0'][10]['r2'] > 0.4


def test_profile_minimum():
    """The held-out forecast with the source switched off (rule R0) is best at the true D; the in-sample loss is
    nearly flat because the free source absorbs the difference (the identifiability caveat)."""
    inp, eig, truth = _synthetic_truth(noise=0.02)
    ctx = npde.Ctx(inp, 'cpu', eig=eig)
    train, test = npde.folds(inp['T'], 3, 200, 10)[1]          # the middle block holds three pulses: D acts on their transients
    r0, loss = {}, {}
    for Dv in (0.0, 100.0, 800.0):                             # 10 vs 100 is within the noise of a 3-point check
        res, model = npde.fit(ctx, 'lowrank', train, D_fixed=Dv, rank=2, steps=400, log=None)
        sc = npde.score(ctx, model, test, train, horizons=(10,), n_boot=20)
        r0[Dv], loss[Dv] = sc['R0'][10]['r2'], res['train_loss']
    print(f'  profile: held-out R0 R² {r0}  train loss {loss}')
    assert r0[100.0] > r0[0.0] and r0[100.0] > r0[800.0], r0


def test_null_flat():
    """Spatially smooth AR(1) noise (no dynamics): the low-rank model's forecast gain over the decay-only model is
    small and the source refit (Rt) does not rescue it."""
    inp, eig, _ = _synthetic_truth()
    rng = np.random.default_rng(1)
    T, H, W = inp['S'].shape
    e = rng.normal(size=(H, W)).astype(np.float32)
    X = np.empty((T, H, W), np.float32)
    for t in range(T):
        e = 0.9 * e + np.sqrt(1 - 0.9 ** 2) * rng.normal(size=(H, W)).astype(np.float32)
        X[t] = e
    X = npde.ndimage.gaussian_filter(X, (0, 2, 2))
    X *= 0.05 / X[:, inp['dom']].std()
    inp['S'] = np.where(inp['dom'][None], X, np.nan)
    ctx = npde.Ctx(inp, 'cpu', eig=eig)
    train, test = npde.folds(inp['T'], 2, 300, 10)[1]
    res, model = npde.fit(ctx, 'lowrank', train, rank=2, steps=300, log=None)
    sc = npde.score(ctx, model, test, train, horizons=(5,), n_boot=50)
    res0, m0 = npde.fit(ctx, 'decay', train, steps=100, log=None)
    sc0 = npde.score(ctx, m0, test, train, horizons=(5,), n_boot=50)
    print(f'  null: D {res["params"]["D"]:.1f} k {res["params"]["k"]:.3f} R0 R² {sc["R0"][5]["r2"]:.3f} vs decay {sc0["R0"][5]["r2"]:.3f} Rt {sc["Rt"][5]["r2"]:.3f}')
    assert sc['R0'][5]['r2'] - sc0['R0'][5]['r2'] < 0.15     # a small gain is expected: mean reversion of the AR(1) noise
    assert sc['Rt'][5]['r2'] - sc0['R0'][5]['r2'] < 0.15


def test_spectral_rates():
    inp, eig, truth = _synthetic_truth()
    ctx = npde.Ctx(inp, 'cpu', eig=eig)
    res = npde.spectral_rates(ctx, lags=(1, 2), window=(330, 420))   # right after the last pulse (frame 324): the compact cloud is still spreading
    L = res['lags'][1]
    print(f'  spectral: D̂ {L["D_hat"]:.1f} (true {truth["D"]}), k̂ {L["k_hat"]:.4f} (true {truth["k"]}), R² {L["r2"]:.2f}')
    assert 25 < L['D_hat'] < 400, (L['D_hat'], L['n_good'])     # few usable modes at D = 100 (Weyl): wide tolerance


def test_models_and_cache_smoke(tmp_path=None):
    """Every model builds, fits a few steps, scores under its rules, and a fit cache round-trips through
    run_fit_job → load_fit → pool (temporary cache directory)."""
    import tempfile
    inp, eig, _ = _synthetic_truth(T=200)
    inp['rois'] = {'nerve_ring': inp['dom'] & (np.arange(inp['W'])[None] > 45), 'procorpus': inp['dom'] & (np.arange(inp['W'])[None] < 25)}
    ctx = npde.Ctx(inp, 'cpu', eig=eig)
    train, test = npde.folds(inp['T'], 2, 100, 5)[1]
    for name, kw in (('decay', {}), ('source0', {}), ('lowrank', dict(k_map=True)), ('neural', {}), ('closure', {})):
        res, model = npde.fit(ctx, name, train, rank=2, steps=6, log=None, **kw)
        sc = npde.score(ctx, model, test, train, horizons=(2, 5), n_boot=20)
        assert all(np.isfinite(sc[r][5]['r2']) for r in sc['rules']), (name, sc['rules'])
        assert np.isfinite(res['params']['D']) and np.isfinite(res['params']['k'])
    with tempfile.TemporaryDirectory() as d:
        out = npde.run_fit_job(inp, 'lowrank', rank=2, steps=6, device='cpu', n_folds=2, log=None, cache_dir=d, ctx=ctx)
        path = npde.fit_path('syn', 'syn', 'lowrank', bin=inp['bin'], cache_dir=d)
        assert os.path.exists(path)
        back = npde.load_fit(path)
        assert back['full']['params']['D'] == out['full']['params']['D']
        assert 'a_maps' in back['full'] and back['full']['pred_movie'].shape == inp['S'].shape
        assert 5 in back['pooled']['R0'] and np.isfinite(back['full']['f_pro'])
        pool = npde.pool('syn', d, log=None)
        assert len(pool['table']) == 1 and 'R0_h5' in pool['table']
        row = npde.fit_row(back)
        assert 0 <= row['budget_residual'] or np.isnan(row['budget_residual'])


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f'PASS {t.__name__} ({time.time() - t0:.0f}s)')
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL {t.__name__}: {e}')
    raise SystemExit(failed)
