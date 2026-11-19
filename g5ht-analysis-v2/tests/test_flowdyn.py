"""flowdyn (notebook 20) on synthetic ground truth: the estimator, the zero-flow illusions it produces, source / sink
localisation, per-position rates, the no-transport models and the signatures that separate them from transport."""
import numpy as np
import pytest

from g5ht_analysis.flowdyn import data as DA, estimate as E, kinetics as KI, project as P, release as RL, run_flowdyn as RUN
from g5ht_analysis.flowdyn import synthetic as SY
from g5ht_analysis.flowdyn.config import PX_UM, Config

CFG = Config().with_(release=dict(n_boot=30), kin=dict(n_perm=100))


def _x_um(B, px):
    return float(np.interp(px, np.arange(B['x_um'].size), B['x_um']))


@pytest.fixture(scope='module')
def runs():
    out = {}
    for kind in ('stationary_bump', 'baseline_shift', 'hetero_decay', 'true_contraction'):
        B = SY.bundle(kind, CFG, T=480)
        EV = DA.events_from_trace(B, CFG)
        out[kind] = (B, RUN.analyze(B, CFG, EV=EV, cache=False, log=None))
    return out


def test_translation_speed_sign_and_units():
    B = SY.bundle('translate', CFG, T=220, v_um_s=1.0)
    u = B['u']
    assert abs(np.nanmedian(u['u_x'][40:180]) - 1.0) < 0.1          # µm/s, + = posterior
    assert abs(np.nanmedian(u['u_y'][40:180])) < 0.05
    assert abs(np.nanmedian(B['uc']['u_x'][60:180]) - 1.0) < 0.15   # the past-only field agrees
    assert B['x_um'][1] - B['x_um'][0] == pytest.approx(PX_UM)


def test_zigzag_events_and_cycles(runs):
    B, A = runs['stationary_bump']
    ev = A['EV']['used']
    assert (ev.kind == 'rise').sum() >= 2 and (ev.kind == 'fall').sum() >= 2
    tr = B['truth']['a']
    for e in ev[ev.kind == 'rise'].itertuples():                     # every rise ends at a true maximum of a(t)
        assert abs(int(np.argmax(tr[e.f0:e.f1 + 8])) + e.f0 - e.f1) <= 4
    assert len(A['cyc']) >= 2 and (A['cyc']['fp'] > A['cyc']['f0']).all()


def test_stationary_bump_looks_like_release_then_contraction(runs):
    """Zero transport: yet a source during the rise and a sink during the fall, both at the bump, and a rank-1
    model reproduces all of it."""
    B, A = runs['stationary_bump']
    x0 = _x_um(B, B['truth']['x_src_px'])
    assert np.nanmax(np.abs(A['R']['x_flow'] - x0)) < 3
    assert np.nanmax(np.abs(A['F']['x_flow'] - x0)) < 3
    assert (A['R']['jump'] > 0.3).all() and (A['F']['jump'] > 0.3).all()
    assert (A['R']['alpha_x'] > 0).all() and (A['F']['alpha_x'] < 0).all()
    assert np.nanmax(np.abs(A['C']['offset_flow'])) < 2
    p = A['cmp'][(A['cmp'].id == 'pooled') & (A['cmp'].model == 'separable')].set_index('kind')['r2']
    assert p['rise'] > 0.95 and p['fall'] > 0.95
    assert abs(A['latency']['latency_s'].median()) < 3               # spreading → converging flips at the signal peak
    assert A['SG']['index'].max() < 0.05 and A['SG']['feat_conv'].abs().max() < 0.05


def test_baseline_shift_moves_the_flip_without_transport(runs):
    """A separable transient on a standing profile: the flip sits at the peak of the *total* profile, away from the
    release site, and drifts as the transient decays; still fully reproduced without transport."""
    B, A = runs['baseline_shift']
    x_src = _x_um(B, B['truth']['x_src_px'])
    assert np.nanmedian(A['R']['x_inc']) == pytest.approx(x_src, abs=3)           # the signal-only estimate is right
    assert np.nanmedian(A['R']['x_flow']) - x_src > 8                             # the flow-based one is biased
    assert np.nanmedian(np.abs(A['C']['sink_minus_peak'])) < 4
    p = A['cmp'][(A['cmp'].id == 'pooled') & (A['cmp'].model == 'separable')].set_index('kind')['r2']
    assert p['fall'] > 0.95
    assert A['C']['peak_drift'].median() > 5


def test_hetero_decay_rates_recovered_and_explain_the_flow(runs):
    B, A = runs['hetero_decay']
    lam_true = B['truth']['lam']
    prof = np.nanmedian(A['FR']['lam'], 0)
    ok = np.isfinite(prof)
    assert ok.sum() > 20
    assert np.corrcoef(prof[ok], lam_true[ok])[0, 1] > 0.95
    assert np.nanmedian(np.abs(prof[ok] / lam_true[ok] - 1)) < 0.25
    assert A['het']['p'] < 0.05 and A['het']['split_r'] > 0.8
    p = A['cmp'][(A['cmp'].id == 'pooled') & (A['cmp'].kind == 'fall')].set_index('model')['r2']
    assert p['local'] > p['separable'] + 0.05 and p['local'] > 0.95 and p['local_cv'] > 0.95
    assert A['SG']['feat_conv'].abs().max() < 0.1


def test_true_contraction_is_told_apart_by_the_signatures(runs):
    """Real advection into a sink: rank-1 models fail, structure moves with the flow and the profile narrows.
    (A free per-pixel rate can still imitate it: transport is not excluded by the 'local' model fitting.)"""
    B, A = runs['true_contraction']
    p = A['cmp'][(A['cmp'].id == 'pooled') & (A['cmp'].kind == 'fall')].set_index('model')['r2']
    assert p['separable'] < 0.5
    sg = A['SG']
    assert sg['feat_conv'].median() > 0.5 * sg['u_conv'].median() > 0
    assert sg['dwidth_dt'].median() < -0.3
    assert (sg['rate_sink'] - sg['rate_flank']).median() > 0.05
    assert A['C']['offset_flow'].median() > 8                        # the sink lies posterior of the source
    for kind in ('stationary_bump', 'hetero_decay'):
        s0 = runs[kind][1]['SG']
        assert s0['feat_conv'].abs().median() < 0.2 * sg['feat_conv'].median()
        assert abs(s0['dwidth_dt'].median()) < 0.2


def test_step_locate_focus_and_log_slope():
    x = np.arange(100) * PX_UM
    u = np.tanh((x - 40.0) / 8.0) + 0.02 * np.sin(x)
    assert RL.step_locate(u, x, +1, CFG.release)['x'] == pytest.approx(40.0, abs=1.5)
    assert np.isnan(RL.step_locate(u, x, -1, CFG.release)['x']) or RL.step_locate(u, x, -1, CFG.release)['score'] < 0.2
    X, Y = np.meshgrid(x, np.arange(40) * PX_UM)
    fo = RL.focus((0.03 * (X - 50))[None], (0.02 * (Y - 20))[None], x, np.arange(40) * PX_UM)
    assert fo['x0'] == pytest.approx(50, abs=0.5) and fo['y0'] == pytest.approx(20, abs=0.5)
    assert fo['ax'] == pytest.approx(0.03, rel=0.02) and fo['ay'] == pytest.approx(0.02, rel=0.02)
    t = np.arange(60)[:, None] * 0.5
    lam = np.array([0.02, 0.05, 0.1])
    Yd = 2.0 * np.exp(-t * lam[None])
    l, r2, n = KI.log_slope(Yd, 0.5)
    assert np.allclose(l, lam, rtol=1e-3) and (r2 > 0.999).all()
    ht = KI.half_time(Yd, 0.5)                                       # the slowest column never halves within 30 s
    assert np.isnan(ht[0]) and np.allclose(ht[1:], np.log(2) / lam[1:], atol=0.5)
    assert KI.redistribution(np.vstack([np.ones((5, 50)), 0.5 * np.ones((5, 50))]), 2, 7)['index'] < 1e-6


def test_eta_null_and_time_normalisation():
    rng = np.random.default_rng(0)
    T, dt = 2000, 0.5
    ons = np.arange(150, 1900, 170)
    y = rng.normal(0, 0.3, T)
    for o in ons:
        y[o:o + 20] += 1.0
    r = P.eta(y, ons, dt, (-10, 20), n_shift=100)
    inside = (r['t'] >= 1) & (r['t'] <= 8)
    assert (r['mean'][inside] > r['null_hi'][inside]).all()
    assert (r['mean'][r['t'] < -2] < r['null_hi'][r['t'] < -2]).mean() > 0.8
    ramp = np.arange(T, dtype=float)
    n = P.eta_norm(ramp, [100, 400], [150, 600], 11)
    assert n['ev'].shape == (2, 11) and np.allclose(n['ev'][0], np.linspace(100, 150, 11))


def test_cache_round_trip(tmp_path):
    B = SY.bundle('stationary_bump', CFG, T=120)
    p = DA.save_flow(B, str(tmp_path / 'x_flow.npz'))
    L = DA.load_flow(CFG, path=p)
    m = np.isfinite(B['u']['u_x'])
    assert (np.isfinite(L['u']['u_x']) == m).all()
    assert np.allclose(L['u']['u_x'][m], B['u']['u_x'][m], atol=2e-3, rtol=2e-3)
    assert L['mask'].dtype == bool and (L['mask'] == B['mask']).all() and L['enc'] is None
    with pytest.raises(ValueError):
        DA.load_flow(CFG.with_(flow=dict(sigma_w_t=9.0)), path=p)
    again = E.flow_of_movie(B['X'], B, CFG.flow)                      # the model-movie path reproduces the field
    both = m & np.isfinite(again['u_x'])
    assert both.sum() > 0.9 * m.sum() and np.corrcoef(again['u_x'][both], B['u']['u_x'][both])[0, 1] > 0.999


# ----------------------------------------------------------------------------- the fit with a gain / loss term (notebook 21)
@pytest.fixture(scope='module')
def source_runs():
    from g5ht_analysis.flowdyn import source as SO
    V, runs = SO.validate(CFG, SO.SourceCfg(models=('mult',)), T=330, kinds=('translate', 'stationary_bump', 'true_contraction'))
    return V.set_index(['movie', 'model', 'phase']), runs


def test_rate_term_keeps_motion_and_removes_decay_in_place(source_runs):
    V, runs = source_runs
    assert V.loc[('translate', 'mult', 'all'), 'rms_ux'] == pytest.approx(1.0, abs=0.1)        # real motion survives
    assert abs(V.loc[('translate', 'mult', 'all'), 'm']) < 0.01
    bc, mu = V.loc[('stationary_bump', 'bc', 'fall')], V.loc[('stationary_bump', 'mult', 'fall')]
    assert mu['rms_ux'] < 0.1 * bc['rms_ux']                                                    # false flow removed
    assert mu['m'] == pytest.approx(-1 / 14, abs=0.02)                                          # and reported as loss
    assert V.loc[('stationary_bump', 'mult', 'rise'), 'rms_ux'] < 0.4 * V.loc[('stationary_bump', 'bc', 'rise'), 'rms_ux']
    assert V.loc[('stationary_bump', 'mult', 'rise'), 'm'] > 0


def test_rate_term_recovers_transport_and_decay_together(source_runs):
    V, runs = source_runs
    bc, mu = V.loc[('true_contraction', 'bc', 'fall')], V.loc[('true_contraction', 'mult', 'fall')]
    assert mu['r_true'] > 0.95 and mu['r_true'] > bc['r_true']
    assert mu['err_ux'] < bc['err_ux']
    assert mu['lam'] == pytest.approx(mu['lam_true'], rel=0.3)                                  # λ = −m − ∇·u
    assert mu['m'] == pytest.approx(mu['m_true'], abs=0.02)


def test_variance_partition_is_consistent(source_runs):
    from g5ht_analysis.flowdyn import source as SO
    _, runs = source_runs
    B, G, EV = runs['stationary_bump']
    F = G['mult']
    ok = np.isfinite(F['r2_full']) & np.isfinite(F['r2_flow']) & np.isfinite(F['r2_rate'])
    assert ok.sum() > 1000
    assert np.allclose((F['uniq_flow'] + F['uniq_rate'] + F['shared'])[ok], F['r2_full'][ok], atol=1e-4)
    assert (F['r2_full'][ok] >= F['r2_flow'][ok] - 0.02).mean() > 0.99                          # nested models
    assert np.allclose(G['bc']['r2_rate'][np.isfinite(G['bc']['r2_rate'])], 0)
    part = SO.partition(G, B, EV)
    falls = part[part.frames == 'falls'].iloc[0]
    assert falls['rate_only'] > falls['flow_only'] and falls['uniq_flow'] < 0.05                # decay in place: rate, not flow
    assert (F['ident'][np.isfinite(F['u_x'])] >= SO.SourceCfg().ident_min).all()


def test_trio_movie_rate_of_change_and_render(runs, tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.flowdyn import movies as MV
    B, A = runs['stationary_bump']
    ev = A['EV']['used']
    R = MV.rate_of_change(B)
    g = np.nanmean(R[:, B['mask']], axis=1)                          # mean ∂S/∂t: + in rises, − in falls
    for e in ev.itertuples():
        m = float(np.mean(g[int(e.f0) + 2:int(e.f1) - 1]))
        assert (m > 0) == (e.kind == 'rise')
    assert np.isnan(R[:, ~B['support']]).all()
    Rf = MV.rate_of_change(B, mode='frac')                           # in-place decay: one fractional rate everywhere
    f = ev[ev.kind == 'fall'].iloc[0]
    v = Rf[int(f.f0) + 4][B['mask']]                                 # (later the bump is below the amplitude gate)
    v = v[np.isfinite(v)]
    assert v.size > 20 and np.all(v < 0) and np.std(v) < 0.1 * abs(np.mean(v))
    mv = MV.TrioMovie(B, A, CFG)
    assert mv.r_thr < 0 and mv.update(int(f.f0) + 6).to_array().ndim == 3
    mv.close()
    p = MV.render_trio(B, A, CFG, out_dir=str(tmp_path), clips=False, t0=int(f.f0), t1=int(f.f0) + 4, log=None)
    assert len(p) == 1 and p[0].endswith('.mp4') and __import__('os').path.getsize(p[0]) > 1000


def test_decay_section_rates_readings_and_figures(runs):
    """Notebook 20 §13: decay windows, the decay rate along A-P, and the two readings of the loss."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from g5ht_analysis.flowdyn import decay as DK, decay_figures as DF
    cfg = CFG.with_(decay=dict(n_boot=50))
    B, A = runs['hetero_decay']
    D = DK.analyze(B, A, cfg)
    assert len(D['table']) == len(A['F']) >= 2 and (D['idx'] >= 0).sum() == D['frames'].size > 20
    assert np.nanmedian(D['RK']['dSdt'][D['frames']]) < 0                         # the decay frames are decays
    k, lam = D['prof']['k_inplace_all'][0], B['truth']['lam']
    ok = np.isfinite(k)
    assert ok.sum() > 20 and np.corrcoef(k[ok], lam[ok])[0, 1] > 0.9              # rate rises along A-P, as put in
    assert np.nanmedian(k[ok] / lam[ok]) == pytest.approx(1.0, abs=0.35)
    assert abs(np.nansum(D['prof']['share_inplace_all'][0]) * PX_UM - 1) < 1e-6   # shares of the whole head's loss
    B, A = runs['stationary_bump']                                                # one rate everywhere, nothing moves
    D = DK.analyze(B, A, cfg)
    kI, kT = D['prof']['k_inplace'][0], D['prof']['k_transport'][0]
    ok = np.isfinite(kI) & np.isfinite(kT)
    assert ok.sum() > 5 and np.nanstd(kI[ok]) < 0.35 * np.nanmedian(kI[ok])       # in place: flat
    assert np.nanmax(kT[ok]) > 1.5 * np.nanmedian(kI[ok])                         # transport reading: a peak at the sink
    x_sink = float(np.nanmedian(A['F']['x_flow']))
    assert abs(D['x'][ok][np.nanargmax(kT[ok])] - x_sink) < 12
    assert 0 <= D['numbers']['frac_loss_est'] <= 1 and len(DK.summary(B, A, D)) > 8
    for f in (DF.fig_kymos, DF.fig_events, DF.fig_average, DF.fig_frames, DF.fig_where_when, DF.fig_rates, DF.fig_rate_flow,
              DF.fig_rate_sink, DF.fig_readings):
        plt.close(f(B, A, D, cfg))
    TS = DK.truth_scenarios(cfg, kinds=('uniform', 'transport_decay'))
    u = TS[0]
    assert np.nanmax(np.abs(u['k_inplace'] - u['lam'])) < 0.005                   # no transport: in place recovers λ
    assert np.nanmax(u['k_transport']) > 3 * u['lam'].max()                       # ... the transport reading does not
    tr = TS[1]
    assert np.nanmax(np.abs(tr['k_inplace'] - tr['lam'])) > 0.02                  # real transport: in place is wrong
    plt.close(DF.fig_truth(cfg, TS))


def test_temporal_lowpass_option():
    dt, T = 0.533, 400
    t = np.arange(T) * dt
    slow, fast = np.sin(2 * np.pi * 0.05 * t), np.sin(2 * np.pi * 0.6 * t)
    X = np.tile((slow + fast)[:, None, None], (1, 3, 4)).astype(np.float32)
    X[50:53, 0, 0] = np.nan
    X[:, 2, 3] = np.nan
    Y = E.lowpass_time(X, dt, 0.2)
    assert np.isnan(Y[50:53, 0, 0]).all() and np.isnan(Y[:, 2, 3]).all() and np.isfinite(Y[:, 1, 1]).all()
    assert np.abs(Y[30:-30, 1, 1] - slow[30:-30]).max() < 0.03          # 0.05 Hz kept without lag, 0.6 Hz removed
    assert np.abs(Y[60:-30, 0, 0] - slow[60:-30]).max() < 0.03          # a gap does not spoil the rest
    with pytest.raises(ValueError):
        E.lowpass_time(X, dt, 2.0)
    # through the estimator: a translating bump keeps its speed; the noise threshold drops with the noise
    cfg = CFG.with_(flow=dict(lowpass_hz=0.2))
    B = SY.bundle('translate', cfg, T=220, v_um_s=1.0)
    assert B['params']['lowpass_hz'] == 0.2
    assert abs(np.nanmedian(B['u']['u_x'][40:180]) - 1.0) < 0.1
    S = SY.build('translate', T=220, v_um_s=1.0)['S']
    S = S + np.random.default_rng(0).normal(0, 0.02 * np.nanmax(S), S.shape).astype(np.float32)
    a, b = E.prepare(S, dt, CFG.flow), E.prepare(S, dt, cfg.flow)
    assert b['noise'] == a['noise']                                     # noise SD is that of the unfiltered frames
    assert E.noise_gradient_rms(b, cfg.flow.sigma_d) < 0.95 * E.noise_gradient_rms(a, CFG.flow.sigma_d)   # τ follows the filter


def test_rate_denoise_option():
    rng = np.random.default_rng(1)
    f = SY.build('true_contraction', T=300, noise=0.0)
    S, dt = f['S'], f['dt']
    sup = E.support_mask(S)
    ok = np.ones(S.shape[0], bool)
    tex = np.where(sup, 1 + 0.5 * rng.normal(0, 1, sup.shape), np.nan).clip(0.2).astype(np.float32)   # fixed fine structure
    clean = S * tex[None]
    noisy = clean + rng.normal(0, 0.03 * np.nanmax(clean), clean.shape).astype(np.float32)
    D, (b, P) = E.rate_denoise(noisy, sup, ok, dt, 3.0, 3.0)
    m = ndimage_erode(sup)
    err0, err1 = np.nanstd((noisy - clean)[:, m]), np.nanstd((D - clean)[:, m])
    assert err1 < 0.6 * err0                                              # closer to the truth than the input
    blur = E.nan_smooth(np.where(sup[None], noisy, np.nan), (3.0 / dt, 3.0, 3.0))
    assert err1 < 0.6 * np.nanstd((blur - clean)[:, m])                   # ... and the fine structure survives
    assert np.isnan(D[:, ~sup]).all() and (P[~sup] == 0).all()
    # through the estimator: translation speed is kept, the option is recorded, 'none' is the default
    cfg = CFG.with_(flow=dict(denoise='rate'))
    B = SY.bundle('translate', cfg, T=220, v_um_s=1.0)
    assert B['params']['denoise'] == 'rate' and CFG.flow_params()['denoise'] == 'none'
    assert abs(np.nanmedian(B['u']['u_x'][40:180]) - 1.0) < 0.15
    with pytest.raises(ValueError):
        E.prepare(S, dt, CFG.with_(flow=dict(denoise='nope')).flow)


def ndimage_erode(mask, n=4):
    from scipy import ndimage
    return ndimage.binary_erosion(mask, iterations=n)
