"""kinematics: posture velocity, movement mixture and A-P cross-correlation on synthetic data with known answers."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from g5ht_analysis.kinematics import apxcorr as AX, movement as M, posture as P
from g5ht_analysis.kinematics.config import Config, XcorrCfg

FS = 20.0


def test_v_posture_recovers_known_speed():
    t = np.arange(0, 60, 1 / FS)
    w = 2 * np.pi * 0.5
    a = np.column_stack([3 * np.cos(w * t), 3 * np.sin(w * t), 0.5 * np.ones_like(t)])
    da = P.derivative(a, np.ones(t.size, bool), FS, 'savgol', 0.5, 3)
    v = P.v_posture(da, 3)
    inner = slice(20, -20)
    assert np.allclose(v[inner], 3 * w, rtol=0.03)         # |d/dt (3 cos, 3 sin)| = 3 w, constant mode adds 0


def test_gaps_give_nan_not_spikes():
    t = np.arange(0, 30, 1 / FS)
    a = np.column_stack([np.sin(t), np.cos(t)])
    valid = np.ones(t.size, bool)
    valid[100:103] = False                                  # 0.15 s: bridged
    valid[300:340] = False                                  # 2 s: splits the trace
    a[~valid] = 50.0                                        # garbage on invalid frames must not leak
    da = P.derivative(a, valid, FS, 'savgol', 0.5, 2, max_gap_s=0.25)
    v = P.v_posture(da, 2)
    assert np.isnan(v[~valid]).all()
    assert np.nanmax(v) < 1.2                               # true speed is 1 rad/s
    assert np.isfinite(v[95:100]).all() and np.isfinite(v[103:108]).all()


def test_to_volumes_mean_and_fraction():
    x = np.arange(10, dtype=float)
    vol = np.array([0, 0, 0, 1, 1, 1, 1, -1, 2, 2])
    ok = np.array([1, 1, 0, 1, 1, 1, 1, 1, 0, 0], bool)
    m, frac = P.to_volumes(x, vol, 3, ok, min_frac=0.5)
    assert m[0] == 0.5 and m[1] == 4.5 and np.isnan(m[2])
    assert np.allclose(frac, [2 / 3, 1, 0])


def test_amount_scaling_is_0_to_1_and_monotone():
    rng = np.random.default_rng(0)
    n, dt = 2000, 0.525
    v = np.exp(rng.standard_normal(n))
    D = pd.DataFrame(dict(t=np.arange(n) * dt, v_post=v, head_vpost=v[::-1].copy(), state=np.zeros(n),
                          k_speed=np.exp(rng.standard_normal(n))))
    cfg = Config().with_(move=dict(smooth_s=0.0, lo_pct=5, hi_pct=95))
    d = SimpleNamespace(D=D, dt=dt, cfg=cfg, name='toy', extra={})
    out = M.add(d)
    p = d.D.p_move.to_numpy()
    assert np.nanmin(p) == 0 and np.nanmax(p) == 1
    assert np.isclose((p == 0).mean(), 0.05, atol=0.01) and np.isclose((p == 1).mean(), 0.05, atol=0.01)
    o = np.argsort(v)
    assert np.all(np.diff(p[o]) >= -1e-12)                               # monotone in the source
    assert np.isclose(out['p_move']['lo_raw'], np.percentile(v, 5))
    assert np.allclose(d.D.p_head.to_numpy(), p[::-1])                  # P(move_head) from its own source only
    tr = M.transitions((np.sin(np.arange(n) * dt / 30) > 0).astype(float), dt, 0.5, 3.0)
    assert len(tr['onset']) >= 5 and len(tr['offset']) >= 5


def _fake(T=1500, B=12, dt=0.525, seed=0):
    rng = np.random.default_rng(seed)
    s = np.convolve(rng.standard_normal(T + 400), np.hanning(25), 'same')[200:200 + T]
    lags = np.linspace(-4, 4, B)                            # s, anterior leads, posterior follows
    K = np.column_stack([np.interp(np.arange(T) * dt - L, np.arange(T) * dt, s) for L in lags])
    K += 0.3 * s.std() * rng.standard_normal(K.shape)
    d = SimpleNamespace(y=s, dt=dt, D=pd.DataFrame(dict(t=np.arange(T) * dt)), cfg=Config())
    return d, K, lags


def test_xcorr_recovers_lags_per_position():
    d, K, lags = _fake()
    xc = XcorrCfg(reference='S', n_shift=40, max_lag_s=10)
    res = AX.xcorr(d, xc, kymo=dict(K=K, x=np.arange(K.shape[1]) * 6.5))
    assert np.allclose(res['peak_lag'], lags, atol=d.dt * 1.01)
    assert res['sig'].all()
    assert res['prop']['slope'] > 0


def test_leave_bin_out_removes_self_correlation():
    rng = np.random.default_rng(1)
    T, B = 1500, 6
    K = rng.standard_normal((T, B))                          # independent positions: no shared signal
    d = SimpleNamespace(y=K.mean(1), dt=0.525, D=pd.DataFrame(dict(t=np.arange(T) * 0.525)), cfg=Config())
    ky = dict(K=K, x=np.arange(B) * 6.5)
    xc = XcorrCfg(n_shift=20, max_lag_s=2)
    i0 = int(round(2 / 0.525))
    r_m0 = AX.xcorr(d, xc, 'm0', kymo=ky)['r'][:, i0]
    r_lbo = AX.xcorr(d, xc, 'm0_lbo', kymo=ky)['r'][:, i0]
    assert (r_m0 > 0.3).all()                                 # ~ 1/sqrt(B): pure self-correlation
    assert (np.abs(r_lbo) < 0.1).all()


def test_despike_removes_single_frame_glitches_keeps_undulation():
    t = np.arange(0, 30, 1 / FS)
    a = np.column_stack([2 * np.sin(2 * np.pi * 0.5 * t), 2 * np.cos(2 * np.pi * 0.5 * t)])
    g = a.copy()
    g[::40] += 3.0                                           # one-frame jumps
    ok = np.ones(t.size, bool)
    v_true = P.v_posture(P.derivative(a, ok, FS, 'savgol', 0.5, 3), 2)
    v_glitch = P.v_posture(P.derivative(g, ok, FS, 'savgol', 0.5, 3), 2)
    v_fix = P.v_posture(P.derivative(P.despike(g, ok, 5), ok, FS, 'savgol', 0.5, 3), 2)
    core = slice(40, -40)
    assert np.nanmax(v_glitch[core]) > 2 * np.nanmax(v_true[core])
    assert np.allclose(np.nanmedian(v_fix[core]), np.nanmedian(v_true[core]), rtol=0.05)


def test_resample_arc_is_invariant_to_visible_length():
    """The same body seen with 700 or 900 µm of centreline visible gives the same angles over the first 500 µm."""
    s_full = np.linspace(0, 900, 2000)
    theta_full = 0.8 * np.sin(2 * np.pi * s_full / 600)
    rows, L = [], np.array([700.0, 900.0, 400.0])
    for l in L:
        s_vis = (np.arange(100) + 0.5) * l / 100                  # NIR sampling: fractions of the visible length
        rows.append(np.interp(s_vis, s_full, theta_full))
    A = np.array(rows)
    R = P.resample_arc(A - A.mean(1, keepdims=True), L, 500.0)
    assert np.allclose(R[0], R[1], atol=0.02)
    assert np.isnan(R[2]).all()                                   # shorter than the analysed stretch
    spl = np.zeros((2, 101, 2)) + 300.0
    spl[1, 10, 0] = 1.0                                           # a point near the nose touches the image edge
    assert P.edge_ok(spl, np.array([800.0, 800.0]), 500.0).tolist() == [True, False]


def test_p_all_is_max_of_shape_and_speed_and_fills_gaps():
    pm = np.array([0.1, 0.8, np.nan, 0.3, np.nan])
    ps = np.array([0.6, 0.2, 0.4, np.nan, np.nan])
    assert np.allclose(M.combine(pm, ps, 'max'), [0.6, 0.8, 0.4, 0.3, np.nan], equal_nan=True)
    r = M.combine(pm, ps, 'rms')
    assert np.isclose(r[0], np.sqrt((0.01 + 0.36) / 2)) and r[2] == 0.4 and r[3] == 0.3
    rng = np.random.default_rng(3)
    n, dt = 1000, 0.525
    D = pd.DataFrame(dict(t=np.arange(n) * dt, v_post=rng.random(n), head_vpost=rng.random(n),
                          k_speed=rng.random(n), state=np.zeros(n)))
    d = SimpleNamespace(D=D, dt=dt, cfg=Config().with_(move=dict(smooth_s=0.0)), name='toy', extra={})
    M.add(d)
    assert (d.D.p_all >= d.D.p_move - 1e-12).all() and (d.D.p_all >= d.D.p_speed - 1e-12).all()
    assert np.allclose(d.D.p_all_speed, (d.D.p_speed > d.D.p_move).astype(float))


def test_catalog_finds_planted_episodes():
    """Synthetic recording with planted still / head-only / slow-reverse / glide stretches: each is found where it
    was planted, and the P's behave as EXPECT says."""
    from g5ht_analysis.kinematics import catalog as CT
    rng = np.random.default_rng(4)
    n, dt = 2400, 0.5
    sp = 0.05 + 0.01 * rng.random(n)                  # mm/s, ordinary crawling
    vel = sp.copy()
    shape = 1.0 + 0.2 * rng.random(n)
    head = 1.0 + 0.2 * rng.random(n)
    body = 1.0 + 0.2 * rng.random(n)
    plant = {'still': slice(200, 240), 'head_only': slice(600, 640), 'slow_reverse': slice(1000, 1040),
             'travel_little_shape': slice(1400, 1440)}
    s = plant['still']; sp[s], vel[s], shape[s], head[s], body[s] = 0.002, 0.0, 0.05, 0.05, 0.05
    s = plant['head_only']; sp[s], vel[s], shape[s], head[s], body[s] = 0.002, 0.0, 0.6, 2.5, 0.3
    s = plant['slow_reverse']; sp[s], vel[s] = 0.03, -0.03
    s = plant['travel_little_shape']; sp[s], vel[s], shape[s] = 0.12, 0.12, 0.1
    D = pd.DataFrame(dict(t=np.arange(n) * dt, k_speed=sp, k_vel=vel, v_post=shape, head_vpost=head, body_vpost=body,
                          state=np.sign(vel), kin_frac=np.ones(n)))
    cfg = Config().with_(move=dict(smooth_s=0.0), cat=dict(smooth_s=0.0, lo_pct=5, hi_pct=90, top_pct=95, vel_thr=0.01))
    d = SimpleNamespace(D=D, dt=dt, cfg=cfg, name='toy', extra={})
    M.add(d)
    E = CT.examples(CT.episodes(d), 1).set_index('cat')
    for k, sl in plant.items():
        assert k in E.index, k
        assert sl.start <= E.loc[k, 'i0'] and E.loc[k, 'i1'] <= sl.stop + 1, (k, E.loc[k, ['i0', 'i1']].tolist())
    chk = CT.check(CT.profile(d), d)
    assert chk.loc['still', 'p_all'].startswith('✓')
    assert chk.loc['head only', 'p_head'].startswith('✓')
    assert chk.loc['travel, little shape change', 'p_all'].startswith('✓')
    assert chk.loc['travel, little shape change', 'p_move'].startswith('✓')    # P(move) low there: speed adds it
    cov = CT.coverage(d)
    assert cov.loc['NIR speed', 'p_all'] >= cov.loc['NIR speed', 'p_move']
    m = CT.missed(d, 'p_move')
    assert len(m) and (m.t0 >= plant['travel_little_shape'].start * dt - 1).any()


def test_lab_xy_matches_locomotion_transform():
    """Kin.lab_xy = g5ht_processing feat_to_world applied to the centreline (x = col, y = row)."""
    from g5ht_analysis.kinematics.data import IMG_CENTRE_XY, Kin
    from g5ht_processing.nir.locomotion import feat_to_world
    from g5ht_processing.nir.params import Params
    rng = np.random.default_rng(5)
    N = 4
    spl = rng.uniform(100, 600, (N, 101, 2))
    stage = rng.uniform(-5, 5, (N, 2))
    k = Kin.__new__(Kin)
    k.stage, k.splines = stage, spl
    got = k.lab_xy(np.arange(N))
    ref = feat_to_world(spl[..., ::-1], stage, Params().center_px, Params().mm_per_px)
    assert np.allclose(got, ref)
    assert tuple(Params().center_px) == IMG_CENTRE_XY
