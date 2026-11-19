"""sigbeh: envelope, behaviour bouts, and the 1-D / A-P analyses on synthetic data with known answers."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from g5ht_analysis.sigbeh import analyses as AN, ap as AP, envelope as EN, events as EV
from g5ht_analysis.sigbeh.config import Config

DT = 0.5


def fake(D: pd.DataFrame, **over):
    cfg = Config().with_(an=dict(n_shift=60, n_null=60, min_shift_s=30.0, **over.get('an', {})),
                         ev=over.get('ev', {}), ap=dict(n_shift=40, min_shift_s=30.0, **over.get('ap', {})))
    D = D.copy()
    if 't' not in D:
        D['t'] = np.arange(len(D)) * DT
    return SimpleNamespace(D=D, dt=DT, cfg=cfg, t=D['t'].to_numpy(float), name='fake', extra={})


def test_envelope_follows_the_modulation_and_brackets_the_trace():
    fs = 20.0
    t = np.arange(0, 120, 1 / fs)
    mod = 1.0 + 0.6 * np.sin(2 * np.pi * t / 60)                       # slow change in vigour
    x = mod * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 0.4 * t)))        # swings between mod / 2 and mod
    for method in ('rolling', 'peaks'):
        up, lo = EN.envelope(x, fs, 2.5, method)
        inner = slice(100, -100)
        assert np.corrcoef(up[inner], mod[inner])[0, 1] > 0.97
        assert np.nanmedian(np.abs(up[inner] - mod[inner]) / mod[inner]) < 0.08
        assert np.nanmedian(np.abs(lo[inner] - mod[inner] / 2) / mod[inner]) < 0.1
        assert (up[inner] >= lo[inner]).all()
    up, lo = EN.envelope(x, fs, 2.5, 'peaks')
    assert (up >= x - 1e-9).all() and (lo <= x + 1e-9).all()


def test_envelope_gaps_stay_nan_and_do_not_leak():
    fs = 20.0
    x = np.abs(np.sin(np.arange(0, 60, 1 / fs)))
    x[200:203] = np.nan                                                # 0.15 s: bridged, but stays NaN in the output
    x[600:700] = np.nan                                                # 5 s: splits
    x[650] = 99.0                                                      # garbage inside... kept finite: must stay local
    up, lo = EN.envelope(x, fs, 2.0)
    assert np.isnan(up[200:203]).all() and np.isnan(up[600:650]).all()
    assert np.nanmax(up[:590]) <= 1.0 + 1e-9 and np.isfinite(up[195]) and np.isfinite(up[205])


def _events_data():
    T = 1200
    state = np.zeros(T)
    state[100:160] = 1; state[200:220] = -1; state[400:520] = 1; state[600:604] = -1; state[800:860] = -1
    rev = (state == -1).astype(float)
    vel = state * 20.0
    S = np.cumsum(np.where(state == 1, -0.01, np.where(state == -1, 0.02, 0.0)))
    D = pd.DataFrame(dict(state=state, rev=rev, vel_um=vel, speed_um=np.abs(vel), S=S, S_s=S,
                          dS=np.gradient(S, DT)))
    return fake(D)


def test_bout_table_durations_intervals_and_signal_change():
    d = _events_data()
    M, thr = EV.masks(d)
    assert set(M) == {'forward', 'pause', 'reverse', 'reversal'}       # no envelope / nose / pumping columns
    B = EV.table(d, M)
    f = B[B.kind == 'forward'].reset_index(drop=True)
    assert list(f.i0) == [100, 400] and np.allclose(f.dur_s, [30.0, 60.0])
    assert np.isnan(f.interval_s[0]) and np.isclose(f.interval_s[1], 150.0) and np.isclose(f.gap_s[1], 120.0)
    assert np.allclose(f.distance_um, [20 * 30.0, 20 * 60.0])
    assert np.allclose(f.dS_bout, [-0.01 * 59, -0.01 * 119])
    r = B[B.kind == 'reverse']
    assert len(r) == 3 and (r.dS_bout > 0).all()
    assert list(EV.onsets(B, 'reverse', min_s=5.0)) == [200, 800]       # the 2 s reversal is too short
    S = EV.summary(B, d)
    assert S.loc['forward', 'bouts'] == 2 and np.isclose(S.loc['forward', 'fraction of time'], 180 / 1200)


def test_continuous_bouts_merge_gaps_and_drop_short_ones():
    T = 600
    x = np.zeros(T)
    x[100:140] = 5; x[142:180] = 5                                     # 1 s gap: merged into one 40 s bout
    x[300:302] = 5                                                     # 1 s: dropped
    x[400:460] = 5
    D = pd.DataFrame(dict(state=np.zeros(T), rev=np.zeros(T), vel_um=np.zeros(T), speed_um=np.zeros(T),
                          S=np.zeros(T), S_s=np.zeros(T), dS=np.zeros(T), vpost_up=x))
    d = fake(D, ev=dict(move_pct=60.0, merge_s=2.0, min_s=2.0))
    M, thr = EV.masks(d)
    b = EV.table(d, M).query("kind == 'moving'")
    assert list(b.i0) == [100, 400] and list(b.i1) == [180, 460]
    h = EV.hysteresis(np.array([0, 2, 1.5, 0.9, 0.5, 1.5, 3.0]), hi=1.8, lo=1.0)
    assert list(h) == [False, True, True, False, False, False, True]


def _coupled(T=2400, seed=0, tau=20.0, lag=0):
    rng = np.random.default_rng(seed)
    from scipy.ndimage import gaussian_filter1d
    b = gaussian_filter1d(rng.normal(size=T), 6)                       # a slow behaviour
    from g5ht_analysis.common.signals import leaky_integral
    S = leaky_integral(b, DT, tau) + 0.02 * rng.normal(size=T)
    S = np.roll(S, lag)
    Ss = gaussian_filter1d(S, 2)
    return fake(pd.DataFrame(dict(S=S, S_s=Ss, dS=np.gradient(Ss, DT), b=b, noise=rng.normal(size=T))))


def test_lagged_correlation_finds_the_planted_lag():
    T = 2400
    rng = np.random.default_rng(1)
    from scipy.ndimage import gaussian_filter1d
    S = gaussian_filter1d(rng.normal(size=T), 8)
    beh = np.roll(S, 12) + 0.05 * rng.normal(size=T)                   # behaviour follows S by 12 volumes = 6 s
    d = fake(pd.DataFrame(dict(S=S, dS=np.gradient(S, DT), b=beh, noise=rng.normal(size=T))))
    L = AN.lagged(d, 'b')
    tab = AN.lag_table({('S', 'b'): L, ('S', 'noise'): AN.lagged(d, 'noise')}).set_index('column')
    assert np.isclose(tab.loc['b', 'best_lag_s'], 6.0, atol=0.5) and tab.loc['b', 'r_best'] > 0.9
    assert tab.loc['b', 'beyond_chance'] and not tab.loc['noise', 'beyond_chance']
    C = AN.corr_table(d, ['b', 'noise'])
    assert C.p_S['b'] < 0.05 and C.p_S['noise'] > 0.05


def test_integration_and_deintegration_recover_the_time_constant():
    d = _coupled(tau=20.0)
    I = AN.integration(d, 'b', taus=(0.0, 5.0, 20.0, 80.0))
    bt = AN.best_tau(I)
    assert bt['tau'] == 20.0 and bt['r'] > 0.95 and bt['r'] > bt['r_tau0'] + 0.1
    Dn = AN.deintegration(d, 'b', taus=(5.0, 20.0, 80.0))
    assert Dn.tau[int(np.nanargmax(Dn.r))] == 20.0 and Dn.r.max() > 0.8      # dS/dt + S/tau recovers the raw behaviour
    assert Dn.r.max() > float(Dn.r[~np.isfinite(Dn.tau)].iloc[0])            # better than dS/dt alone
    assert abs(AN.best_tau(AN.integration(d, 'noise', taus=(0.0, 20.0)))['r']) < 0.2


def test_phase_plane_and_binned_recover_a_dependence_on_the_slope():
    rng = np.random.default_rng(2)
    T = 3000
    t = np.arange(T) * DT
    S = np.sin(2 * np.pi * t / 100)
    dS = np.gradient(S, DT)
    beh = 5.0 * (dS < 0) + 0.3 * rng.normal(size=T)                    # high while the signal falls
    d = fake(pd.DataFrame(dict(S=S, S_s=S, dS=dS, b=beh)))
    pp = AN.phase_plane(d, 'b', nbins=8, min_count=3)
    yc = (pp['ye'][:-1] + pp['ye'][1:]) / 2
    assert np.nanmean(pp['mean'][yc < 0]) > 4.0 and np.nanmean(pp['mean'][yc > 0]) < 1.0
    bd = AN.binned(d, 'dS', 'b')
    assert bd['bins'].y.iloc[0] > 4 and bd['bins'].y.iloc[-1] < 1 and bd['rho'] < -0.7


def test_cycle_tuning_finds_the_preferred_phase():
    T = 4000
    t = np.arange(T) * DT
    ph = (2 * np.pi * t / 120 + np.pi) % (2 * np.pi) - np.pi
    cyc = np.floor(t / 120)
    rng = np.random.default_rng(3)
    beh = np.cos(ph - np.pi / 2) + 0.2 * rng.normal(size=T)            # peaks at phase +pi/2 ('falling')
    d = fake(pd.DataFrame(dict(phase=ph, cycle=cyc, b=beh, noise=rng.normal(size=T))))
    r = AN.cycle_tuning(d, 'b')
    assert abs(r['preferred_phase'] - np.pi / 2) < 0.3 and r['p'] < 0.05 and r['depth'] > 1.5
    assert AN.cycle_tuning(d, 'noise')['p'] > 0.05


def test_hazard_rises_where_onsets_were_planted_and_is_flat_otherwise():
    rng = np.random.default_rng(4)
    T = 6000
    from scipy.ndimage import gaussian_filter1d
    S = gaussian_filter1d(rng.normal(size=T), 25)                      # irregular: a pure sine would make every
    S /= S.std()                                                       # time shift look phase-locked too
    dS = np.gradient(S, DT)
    falling = np.flatnonzero(dS < np.percentile(dS, 20))
    planted = np.sort(rng.choice(falling, 60, replace=False))          # onsets only while S falls steeply
    random = np.sort(rng.choice(T, 60, replace=False))
    d = fake(pd.DataFrame(dict(S=S, S_s=S, dS=dS)), an=dict(hazard_horizon_s=5.0, hazard_bins=6))
    hp = AN.hazard(d, planted)
    assert hp.p_onset.iloc[0] > 2 * hp.attrs['chance'] and hp.p_onset.iloc[-1] < hp.attrs['chance']
    assert hp.attrs['trend'] < -0.8 and hp.attrs['trend_p'] < 0.05
    assert hp.p_onset.iloc[0] > hp.null_hi.iloc[0]
    hr = AN.hazard(d, random)
    assert hr.attrs['trend_p'] > 0.05
    risk = np.ones(T, bool); risk[:T // 2] = False
    assert AN.hazard(d, planted, at_risk=risk).n.sum() < hp.n.sum()


def test_triggered_average_and_excursion_change():
    T = 3000
    y = np.zeros(T)
    idx = np.arange(200, 2800, 150)
    for i in idx:
        y[i + 4:i + 30] += 1.0                                         # response 2 s after each event
    d = fake(pd.DataFrame(dict(S=y + 0.05 * np.random.default_rng(5).normal(size=T))),
             an=dict(trig_pre_s=20.0, trig_post_s=30.0, baseline_s=(-10.0, -1.0), resp_s=(3.0, 12.0)))
    tr = AN.triggered(d, idx, 'S')
    rr = AN.response(tr, d=d)
    assert tr['n'] == len(idx) and abs(rr['resp'] - 1.0) < 0.1 and rr['outside']
    assert abs(np.nanmean(tr['mean'][tr['t'] < -1])) < 0.05
    ev = pd.DataFrame(dict(id=['R01', 'F01'], kind=['rise', 'fall'], t0=[100.0, 400.0], t1=[150.0, 450.0], amp=[1, -1]))
    D = pd.DataFrame(dict(b=np.r_[np.zeros(200), np.ones(100), np.zeros(700)]))     # high from 100 s to 150 s
    d2 = fake(D)
    X = AN.in_excursions(d2, ev, 'b').set_index('kind')
    assert X.change['rise'] > 0.9 and abs(X.change['fall']) < 0.05


def test_ap_map_recovers_a_lag_that_grows_along_the_body():
    rng = np.random.default_rng(6)
    from scipy.ndimage import gaussian_filter1d
    T, B = 2400, 10
    beh = gaussian_filter1d(rng.normal(size=T), 5)
    K = np.stack([np.roll(beh, 2 * b) for b in range(B)], 1) + 0.05 * rng.normal(size=(T, B))   # 1 s more per position
    d = fake(pd.DataFrame(dict(b=beh, noise=rng.normal(size=T))), ap=dict(max_lag_s=15.0, peak_win_s=12.0))
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    r = AP.xcorr(d, 'b')
    assert r['sig'].all() and np.allclose(r['peak_lag'], np.arange(B) * 1.0, atol=0.5)
    assert np.isclose(r['slope'], 0.1, atol=0.02)                      # s per µm
    assert not AP.xcorr(d, 'noise')['sig'].any()
    idx = np.arange(200, 2200, 100)
    K2 = 0.05 * rng.normal(size=(T, B))
    for i in idx:
        K2[i + 2:i + 30, :5] += 1.0                                    # only the anterior half responds
    d.extra['sigbeh_kymo'] = dict(K=K2, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    d.cfg = d.cfg.with_(an=dict(trig_pre_s=20.0, trig_post_s=30.0, baseline_s=(-10.0, -1.0)))
    tk = AP.triggered_kymo(d, idx)
    post = (tk['t'] > 2) & (tk['t'] < 12)
    assert tk['mean'][:5][:, post].mean() > 0.9 and abs(tk['mean'][5:][:, post].mean()) < 0.1
    assert np.nanmax(np.abs(tk['mean'])) > tk['fwer']


def test_ap_cycle_tuning_follows_each_positions_own_phase():
    """Positions 0-4 carry S; positions 5-9 carry S delayed by a quarter cycle. A behaviour tied to the peak of S
    then sits at 'peak' of the first group's phase and a quarter cycle EARLIER ('rising') in the second group's;
    the measured phase offset to S predicts exactly that. Unrelated noise positions show no tuning."""
    rng = np.random.default_rng(8)
    T, B, P = 6000, 12, 120.0
    t = np.arange(T) * DT
    wob = np.cumsum(rng.normal(size=T)) * 0.06                         # irregular cycle, so the shift null works
    th = 2 * np.pi * t / P + wob
    S = np.cos(th)
    K = np.stack([np.cos(th - (np.pi / 2 if b >= 5 else 0.0)) for b in range(B)], 1) + 0.1 * rng.normal(size=(T, B))
    from scipy.ndimage import gaussian_filter1d
    K[:, 10:] = gaussian_filter1d(rng.normal(size=(T, 2)), 40, axis=0) * 8      # two positions unrelated to S
    beh = np.cos(th) + 0.3 * rng.normal(size=T)                        # highest at the peak of S
    ph = np.angle(np.exp(1j * th))
    d = fake(pd.DataFrame(dict(S=S, phase=ph, b=beh, noise=rng.normal(size=T))))
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    lp = AP.local_phase(d)
    assert np.allclose(lp['lead_rad'][:5], 0, atol=0.15) and np.allclose(lp['lead_rad'][5:10], -np.pi / 2, atol=0.2)
    assert lp['lock'][:10].min() > 0.9 and lp['lock'][10:].max() < 0.6 and (lp['lock'] > lp['lock_null95'])[:10].all()
    assert abs(lp['period_S'] - P) < 15
    r = AP.cycle_tuning(d, 'b')
    assert r['mean'].shape == (B, 16) and abs(r['ref_preferred']) < 0.2 and r['ref_p'] < 0.05
    assert np.allclose(r['preferred'][:5], 0, atol=0.25) and np.allclose(r['preferred'][5:10], -np.pi / 2, atol=0.3)
    assert r['sig'][:10].all() and not r['sig'][10:].any()
    assert (r['diff_rms'][5:10] > r['diff_null95'][5:10]).all() and r['diff_rms'][:5].max() < 0.25 * r['diff_rms'][5:10].min()
    n = AP.cycle_tuning(d, 'noise')
    assert not n['sig'].any() and n['ref_p'] > 0.05
    assert AP.cycle_table({'b': r, 'noise': n}).loc['b', 'positions_beyond_chance'] == '10/12'
    # 12d2: the behaviour follows S only, so the "if only S" map reproduces the quarter-cycle slant of positions
    # 5-9 (which 'diff' wrongly flags above) and nothing is left over
    assert np.allclose(np.angle(np.exp(1j * (r['pred_preferred'][:10] - r['preferred'][:10]))), 0, atol=0.3)
    assert not r['resid_sig'].any() and (r['resid_rms'][5:10] < 0.5 * r['diff_rms'][5:10]).all()
    assert AP.cycle_table({'b': r}).loc['b', 'positions_beyond_S_alone'] == '0/12'


def test_ap_cycle_residual_flags_only_a_position_that_drives_the_behaviour():
    """Positions 6-9 oscillate with their OWN irregular cycle, unrelated to S, and the behaviour follows that cycle:
    the "if only S" map cannot reproduce it, so the residual is beyond chance there and nowhere else."""
    rng = np.random.default_rng(11)
    T, B, P = 6000, 10, 120.0
    t = np.arange(T) * DT
    th = 2 * np.pi * t / P + np.cumsum(rng.normal(size=T)) * 0.06
    th2 = 2 * np.pi * t / 95.0 + np.cumsum(rng.normal(size=T)) * 0.06
    K = np.stack([np.cos(th2 if b >= 6 else th) for b in range(B)], 1) + 0.1 * rng.normal(size=(T, B))
    d = fake(pd.DataFrame(dict(S=np.cos(th), phase=np.angle(np.exp(1j * th)), b=np.cos(th2) + 0.3 * rng.normal(size=T))))
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    r = AP.cycle_tuning(d, 'b')
    assert r['resid_sig'][6:].all() and not r['resid_sig'][:6].any()


def test_phase_kymo_reads_every_position_on_the_clock_of_S_and_split_finds_a_planted_shape():
    """Position b peaks b seconds after S. On the clock of S each row's peak moves later along the body (ahead_s =
    -b). During 'reversals' (blocks unrelated to the phase) positions 0-2 carry +1 extra: the split finds it there."""
    rng = np.random.default_rng(12)
    T, B, P = 6000, 8, 120.0
    t = np.arange(T) * DT
    th = 2 * np.pi * t / P + np.cumsum(rng.normal(size=T)) * 0.03
    K = np.stack([np.cos(th - 2 * np.pi * b / P) for b in range(B)], 1) + 0.1 * rng.normal(size=(T, B))
    rev = np.zeros(T)
    for s0 in rng.choice(np.arange(0, T - 60), 60, replace=False):
        rev[s0:s0 + 40] = 1
    K2 = K.copy()
    K2[rev == 1, :3] += 1.0
    D = pd.DataFrame(dict(S=np.cos(th), phase=np.angle(np.exp(1j * th)), rev=rev, vel_um=np.where(rev == 1, -5.0, 5.0),
                          state=np.where(rev == 1, -1.0, 1.0)))
    d = fake(D)
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    pk = AP.phase_kymo(d)
    assert np.allclose(pk['ahead_s'], -np.arange(B), atol=1.5) and set(pk['beh']) == {'vel_um', 'rev'}
    assert np.allclose(np.angle(np.exp(1j * (AP.phase_kymo(d, deriv=True)['hi'] - pk['hi']))), -np.pi / 2, atol=0.35)
    d2 = fake(D)
    d2.extra['sigbeh_kymo'] = dict(K=K2, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    sp = AP.phase_kymo_split(d2, 'reversal', relative=False)
    assert sp['sig'][:3].any(1).all() and not sp['sig'][3:].any()
    assert np.nanmean(sp['diff'][:3]) > 0.8 and abs(np.nanmean(sp['diff'][3:])) < 0.2
    assert AP.split_table(sp)['beyond chance'].tolist() == [True] * 3 + [False] * 5


# ----------------------------------------------------------------------------- falls vs reversals, hazard maps
def _irregular(T, seed, sigma=25):
    from scipy.ndimage import gaussian_filter1d
    S = gaussian_filter1d(np.random.default_rng(seed).normal(size=T), sigma)
    return S / S.std()


def test_falls_are_classified_by_their_reversals_and_compared_with_chance():
    from g5ht_analysis.sigbeh import revfall as RF
    T = 4000
    starts = np.arange(200, 3800, 200)                                 # 18 falls of 20 s, one every 100 s
    kept = pd.DataFrame(dict(id=[f'F{i:02d}' for i in range(len(starts))], kind='fall', i0=starts, i1=starts + 40,
                             t0=starts * DT, t1=(starts + 40) * DT, amp=-1.0, t50=10.0))
    rev = np.zeros(T)
    for j, s in enumerate(starts):
        if j % 3 == 0:
            rev[s + 10:s + 20] = 1                                     # starts 5 s into the fall
        elif j % 3 == 1:
            rev[s - 12:s - 4] = 1                                      # starts 6 s before, over before the fall
    d = fake(pd.DataFrame(dict(rev=rev)), an=dict(rev_pre_s=10.0))
    tab = RF.fall_table(d, kept)
    assert list(tab.cls[:3]) == ['during', 'just before', 'none'] and tab.with_rev.sum() == 12
    assert np.isclose(tab.t_first_rev[0], 5.0) and np.isclose(tab.lat_frac[0], 0.25) and np.isclose(tab.t_prev_rev[1], -6.0)
    rev2 = rev.copy(); rev2[starts[2] - 6:starts[2] + 6] = 1           # reversal straddling the start of a fall
    assert RF.fall_table(fake(pd.DataFrame(dict(rev=rev2))), kept).cls[2] == 'already reversing'
    sm = RF.fall_summary(d, tab).set_index('cls')
    assert np.isclose(sm.frac['any reversal'], 2 / 3) and np.isclose(sm.frac['none'], 1 / 3)
    assert sm.frac['any reversal'] > sm.chance_hi['any reversal'] and sm.p['any reversal'] < 0.05
    loc = RF.reversal_location(d, kept)
    assert loc.n_onsets['in a fall'] == 6 and loc.n_onsets['outside both'] == 6 and np.isclose(loc.frac_time['in a fall'], 18 * 41 / T)
    sp = RF.split_rows(d, tab, kept, align='t50')
    assert len(sp['with a reversal']) == 12 and len(sp['without a reversal']) == 6 and sp['without a reversal'][0] == starts[2] + 20


def test_compare_kymo_finds_a_difference_only_where_it_was_planted():
    rng = np.random.default_rng(11)
    T, B = 4000, 10
    K = 0.3 * rng.normal(size=(T, B))
    idx = np.arange(200, 3800, 90)
    a, b = idx[::2], idx[1::2]
    for i in idx:
        K[i:i + 30] -= 1.0                                             # every event: the whole head falls
    for i in a:
        K[i + 4:i + 30, :4] -= 1.0                                     # class a only: the anterior falls further
    d = fake(pd.DataFrame(dict(S=np.zeros(T))), an=dict(trig_pre_s=20.0, trig_post_s=30.0, baseline_s=(-10.0, -1.0), n_perm=200))
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    c = AP.compare_kymo(d, a, b)
    post = (c['t'] > 3) & (c['t'] < 14)
    assert c['n_a'] == len(a) and c['A_a'].shape == (len(a), len(c['t']), B)
    assert abs(c['diff'][:4][:, post].mean() + 1.0) < 0.15 and abs(c['diff'][4:][:, post].mean()) < 0.15
    assert (np.abs(c['z'][:4][:, post]) > c['fwer']).mean() > 0.9 and (np.abs(c['z'][4:]) > c['fwer']).mean() < 0.02
    assert c['p_rms'] < 0.02
    same = AP.compare_kymo(d, b[::2], b[1::2])
    assert same['p_rms'] > 0.01 and (np.abs(same['z']) > same['fwer']).mean() < 0.02


def test_hazard_maps_put_the_effect_at_the_right_horizon_and_lag():
    rng = np.random.default_rng(12)
    T = 8000
    S = _irregular(T, 12)
    dS = np.gradient(S, DT)
    low = np.flatnonzero((dS < np.percentile(dS, 15)) & (np.arange(T) < T - 100))
    on = np.sort(rng.choice(low, 80, replace=False)) + 30              # onsets 15 s AFTER a steep fall
    d = fake(pd.DataFrame(dict(S=S, S_s=S, dS=dS)),
             an=dict(hazard_horizons_s=(5.0, 10.0, 20.0, 30.0), hazard_lag_max_s=40.0, hazard_lag_step_s=10.0, hazard_bins=5))
    iv = AN.hazard_map(d, on, 'dS', kind='intervals')
    assert iv['p'].shape == (5, 4) and np.allclose(iv['w_lo'], [0, 5, 10, 20])
    assert int(np.nanargmax(iv['ratio'][0])) == 2 and iv['ratio'][0, 2] > 2 and iv['z'][0, 2] > iv['fwer']
    cum = AN.hazard_map(d, on, 'dS', kind='horizons')
    assert cum['ratio'][0, 0] < cum['ratio'][0, 2] > 1.5 and cum['trend'][2] < -0.8 and cum['z'][0, 2] > cum['fwer']
    lg = AN.hazard_map(d, on, 'dS', kind='lags')
    j = int(np.nanargmax(lg['z'][0]))
    assert lg['w_lo'][j] == 10.0 and lg['z'][0, j] > lg['fwer']
    assert np.nanmax(np.abs(lg['z'][:, lg['w_hi'] <= -20])) < lg['fwer']   # nothing well before the fall
    rnd = AN.hazard_map(d, np.sort(rng.choice(T, 80, replace=False)), 'dS', kind='lags')
    assert (np.abs(rnd['z']) > rnd['fwer']).mean() < 0.1
    hs = AN.hazard(d, on, x='S')
    assert hs.attrs['x'] == 'S' and np.allclose(hs.x_mid, hs.dS_mid)
    onj = np.sort(rng.choice(np.flatnonzero((S > np.percentile(S, 80)) & (dS < 0) & (np.arange(T) < T - 30)), 80, replace=False)) + 4
    hj = AN.hazard_joint(d, onj, horizon_s=5.0, nbins=4)
    assert hj['p'].shape == (4, 4) and hj['ratio'][:2, 3].max() == np.nanmax(hj['ratio']) and hj['ratio'][3, 0] < 1
    ph = np.angle(np.exp(1j * np.cumsum(0.02 + 0.06 * rng.normal(size=T))))   # irregular: a regular cycle
    # keeps shifted onsets phase-locked, and the shift null then cannot see the tuning
    onp = np.sort(rng.choice(np.flatnonzero((np.abs(ph - np.pi / 2) < 0.3) & (np.arange(T) < T - 30)), 60, replace=False)) + 2
    hp = AN.hazard(fake(pd.DataFrame(dict(phase=ph)), an=dict(hazard_horizon_s=3.0)), onp, x='phase')
    assert len(hp) == 8 and abs(hp.x_mid[int(np.argmax(hp.p_onset))] - np.pi / 2) < 0.8 and hp.attrs['depth_p'] < 0.05


def test_ap_hazard_peaks_at_the_position_that_drives_the_onsets():
    rng = np.random.default_rng(13)
    T, B = 8000, 8
    from scipy.ndimage import gaussian_filter1d
    K = gaussian_filter1d(rng.normal(size=(T, B)), 20, axis=0)
    K /= K.std(0)
    S = K.mean(1)
    hi = np.flatnonzero((K[:, 2] > np.percentile(K[:, 2], 85)) & (np.arange(T) < T - 40))
    on = np.sort(rng.choice(hi, 90, replace=False)) + 4                # onsets 2 s after position 2 is high
    d = fake(pd.DataFrame(dict(S=S, S_s=S, dS=np.gradient(S, DT))), an=dict(hazard_horizons_s=(5.0, 10.0)))
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    r = AP.hazard(d, on)
    assert r['p'].shape == (2, B, 5) and r['depth'].shape == (2, B)
    assert int(np.argmax(r['depth'][0])) == 2 and r['sig'][0, 2] and r['sig'][0].sum() <= 2
    assert r['depth'][0, 2] > 2 * abs(r['ref_depth'][0]) and r['diff_rms'][0, 2] > r['diff_null95'][0, 2]
    assert AP.hazard_table({'k': r}, 5.0).loc['k', 'x_of_largest_um'] == 20.0
    assert not AP.hazard(d, np.sort(rng.choice(T, 90, replace=False)))['sig'].any()


def test_coherence_recovers_the_frequency_and_the_lag():
    rng = np.random.default_rng(14)
    T = 4000
    t = np.arange(T) * DT
    th = 2 * np.pi * t / 100 + np.cumsum(rng.normal(size=T)) * 0.02     # ~100 s cycle, slightly irregular
    S = np.cos(th) + 0.3 * rng.normal(size=T)
    beh = np.roll(np.cos(th), 40) + 0.3 * rng.normal(size=T)           # the behaviour 20 s AFTER the signal
    d = fake(pd.DataFrame(dict(S=S, b=beh, noise=rng.normal(size=T))))
    c = AN.coherence(d, 'b')
    assert abs(c['period_osc'] - 100) < 25 and c['coh_osc'] > 0.9 and c['p_osc'] < 0.05 and c['coh_osc'] > c['fwer']
    assert abs(c['lag_osc'] - 20) < 5
    assert AN.coherence(d, 'noise')['p_osc'] > 0.05


def _synthetic_worm(seed, name, coupled=True):
    """A worm whose reversals start a few seconds after S starts falling steeply (``coupled``) or at random."""
    rng = np.random.default_rng(seed)
    T, B = 3000, 8
    S = _irregular(T, seed, 30)
    dS = np.gradient(S, DT)
    from scipy.signal import hilbert, find_peaks
    ph = np.angle(hilbert(S))
    cand = np.flatnonzero((dS < np.percentile(dS, 15)) & (np.arange(T) < T - 60) & (np.arange(T) > 60))
    on = np.sort(rng.choice(cand if coupled else np.arange(60, T - 60), 40, replace=False))
    on = on[np.r_[True, np.diff(on) > 16]] + 8
    rev = np.zeros(T)
    for i in on:
        rev[i:i + 8] = 1
    speed = 30 + 10 * rng.normal(size=T) - 10 * S
    mov = np.clip(1.0 - 0.5 * S + 0.3 * rng.normal(size=T), 0, None)
    K = S[:, None] + 0.3 * rng.normal(size=(T, B))
    D = pd.DataFrame(dict(S=S, S_s=S, dS=dS, phase=ph, cycle=np.cumsum(np.r_[0, np.diff(ph) < -3]), rev=rev,
                          state=np.where(rev == 1, -1.0, 1.0), vel_um=np.where(rev == 1, -20.0, 20.0), speed_um=speed,
                          vpost_up=mov))
    d = fake(D, an=dict(n_perm=50, trig_pre_s=15.0, trig_post_s=30.0, baseline_s=(-10.0, -1.0)))
    d.name, d.units = name, 'pooled SD'
    d.extra['sigbeh_kymo'] = dict(K=K, x=20 + np.arange(B) * 6.5, support=np.ones(B, bool))
    pk, tr = find_peaks(S, prominence=0.5)[0], find_peaks(-S, prominence=0.5)[0]
    ext = sorted([(i, 1) for i in pk] + [(i, -1) for i in tr])
    rows = [dict(id=f'{"F" if s0 > 0 else "R"}{n:02d}', kind='fall' if s0 > 0 else 'rise', i0=i0, i1=i1, t0=i0 * DT,
                 t1=i1 * DT, amp=S[i1] - S[i0], t50=(i1 - i0) * DT / 2)
            for n, ((i0, s0), (i1, s1)) in enumerate(zip(ext[:-1], ext[1:])) if s0 != s1]
    return d, pd.DataFrame(rows)


def test_per_worm_files_pool_and_every_new_figure_draws(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from g5ht_analysis.sigbeh import figures as F, pooled as PL, revfall as RF, run_sigbeh as RUN
    monkeypatch.setattr(RUN, 'out_dir', lambda: str(tmp_path))
    worms = [(f'w{i}', 'g5ht', True) for i in range(4)] + [(f'c{i}', 'gfp', False) for i in range(3)]
    for i, (name, grp, coupled) in enumerate(worms):
        d, kept = _synthetic_worm(20 + i, name, coupled)
        B = EV.table(d)
        out = RUN.run_extra(d, kept, B, group=grp)
        assert all(k in out for k in ('falls', 'hazard', 'fallstack', 'frames', 'coherence'))
    cfg = d.cfg
    # pooled: the coupled group shows more reversal onsets after steep falls, the random group does not
    hz = PL.hazard('reversal', 'dS', 'horizons')
    assert hz['g5ht']['W'].shape[0] == 4 and hz['g5ht']['mean'][0].mean() > 0.5 > abs(hz['gfp']['mean'][0].mean())
    assert hz['g5ht']['mean'][0].mean() > -hz['g5ht']['mean'][-1].mean() > 0
    FR = RUN.load_summaries('fallrev')
    any_ = FR[(FR.kind == 'fall') & (FR.cls == 'any reversal')].groupby('group')
    assert (any_.frac.mean() - any_.chance.mean())['g5ht'] > 0.15 > abs((any_.frac.mean() - any_.chance.mean())['gfp'])
    km = PL.kymo(n_perm=30)
    assert set(km['counts'].group) == {'g5ht', 'gfp'} and km['g5ht']['diff'].shape == (len(km['x']), len(km['t']))
    pr = PL.profile('reversal')
    assert pr['g5ht']['W'].shape == (4, len(pr['x']))
    T = PL.onset_model()
    sm = PL.onset_summary(T).set_index(['group', 'model'])
    assert sm.loc[('g5ht', '+ dS/dt'), 'mean_dbits'] > 0.1 and sm.loc[('g5ht', '+ dS/dt'), 'improved'] == '4/4'
    assert sm.loc[('gfp', '+ dS/dt'), 'mean_dbits'] < 0.05
    # every new figure runs on one worm and on the pooled results
    d, kept = _synthetic_worm(20, 'w0')
    B = EV.table(d)
    M, _ = EV.masks(d)
    tab = RF.fall_table(d, kept)
    F.fall_reversal_raster(d, tab, cfg)
    F.fall_reversal_summary(RF.fall_summary(d, tab), RF.reversal_location(d, kept), cfg, d)
    sp = RF.split_rows(d, tab, kept)
    F.kymo_compare(AP.compare_kymo(d, *sp.values()), cfg, d)
    F.kymo_compare(AP.compare_kymo(d, sp['with a reversal'], sp['without a reversal'][:2]), cfg, d)
    es = RUN.event_sets(d, B, M)
    for x in ('dS', 'S', 'phase'):
        F.hazard_grid({k: AN.hazard(d, ix, at_risk=r, x=x) for k, (ix, r) in es.items()}, cfg, d)
    for kind in ('horizons', 'intervals', 'lags'):
        F.hazard_heatmap({f'{k} | {x}': AN.hazard_map(d, ix, x, kind=kind) for k, (ix, r) in es.items() for x in ('S', 'dS')}, cfg, d)
    F.hazard_joint_grid({k: AN.hazard_joint(d, ix, at_risk=r) for k, (ix, r) in es.items()}, cfg, d)
    R = {k: AP.hazard(d, ix, at_risk=r) for k, (ix, r) in es.items()}
    F.ap_hazard_maps(R, cfg, d); F.ap_hazard_maps(R, cfg, d, kind='diff'); F.ap_hazard_profile(R, cfg, d, horizon_s=10.0)
    d.cfg = d.cfg.with_(beh=dict(cols=('speed_um', 'vpost_up')))
    F.coherence_grid({c: AN.coherence(d, c) for c in ('speed_um', 'vpost_up')}, cfg, d)
    F.pooled_falls(FR, cfg); F.pooled_hazard(hz, cfg); F.pooled_hazard(PL.hazard('reversal', kind='joint'), cfg)
    F.pooled_hazard(PL.hazard('move_stop', 'S', 'lags'), cfg); F.pooled_hazard(PL.hazard('reversal', kind='phase'), cfg)
    F.pooled_profile(pr, cfg); F.pooled_kymo(km, cfg); F.onset_model(T, cfg)
    plt.close('all')


# ----------------------------------------------------------------------------- motion energy
def _motion_inputs(seed=0, fs=20.0, n=24000):
    """20 Hz v_posture / speed / velocity with four planted states in blocks: still, head only (shape change, no
    translation), forward crawl (both), glide (translation, little shape change)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    blk = (np.arange(n) // int(30 * fs)) % 4
    amp_v = np.array([0.15, 3.0, 4.0, 0.6])[blk]
    amp_s = np.array([1.0, 2.0, 30.0, 25.0])[blk]
    v = amp_v * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 1.5 * t))) + 0.05 * np.abs(rng.standard_normal(n))
    sp = np.abs(amp_s + 1.0 * rng.standard_normal(n))
    return t, blk, v, sp


def test_motion_energy_scale_and_glitches():
    from g5ht_analysis.sigbeh import motion as MO
    from g5ht_analysis.sigbeh.config import Config
    cfg = Config()
    t, blk, v, sp = _motion_inputs()
    r = MO.energy(v, sp, 20.0, cfg.motion, cfg.env)
    E = r['E']
    assert np.nanmin(E) >= 0 and np.nanmedian(E[blk == 0]) < 0.1                    # still -> near zero
    assert abs(np.nanpercentile(r['post'], 95) - 1) < 1e-6 and abs(np.nanpercentile(r['trans'], 95) - 1) < 1e-6
    np.testing.assert_allclose(E, np.sqrt(0.5 * r['post'] ** 2 + 0.5 * r['trans'] ** 2), equal_nan=True)
    assert np.nanmedian(E[blk == 0]) < np.nanmedian(E[blk == 1]) < np.nanmedian(E[blk == 2])
    # 0.2 % single-frame glitches of 100 rad/s: the default barely changes, min-max without clipping collapses
    vg = v.copy()
    vg[np.random.default_rng(1).choice(len(v), 48, replace=False)] = 100.0
    rg = MO.energy(vg, sp, 20.0, cfg.motion, cfg.env)
    assert rg['clip_frac'] > 0 and np.nanmax(rg['v_clip']) < 20
    assert np.nanmedian(np.abs(rg['E'] - E)) < 0.02 and abs(rg['scale']['up'] / r['scale']['up'] - 1) < 0.05
    G = MO.glitch_shift(vg, sp, 20.0, cfg.motion, cfg.env)
    assert abs(G.loc[('unclipped', 'minmax'), 'change']) > 1.0 > 0.1 > abs(G.loc[('clipped', 'p95'), 'change'])
    c = MO.candidates(vg, sp, 20.0, cfg.motion, cfg.env)
    assert np.nanmedian(c['scale: min-max, no glitch clipping']['post'][blk == 2]) < 0.2    # squashed by the glitches
    assert np.nanmin(c['scale: mad']['post']) < 0                                    # z-like scaling is signed
    # NaN in one input -> NaN energy there, not elsewhere
    sn = sp.copy(); sn[5000:5400] = np.nan
    En = MO.energy(v, sn, 20.0, cfg.motion, cfg.env)['E']
    assert np.isnan(En[5100]) and np.isfinite(En[4000]) and np.isfinite(En[7000])
    # fixed references give the same number for the same movement whatever else the recording contains
    from dataclasses import replace
    mf = replace(cfg.motion, v_ref=5.0, v_ref_inst=3.0, speed_ref=30.0)
    a = MO.energy(v, sp, 20.0, mf, cfg.env)['E'][:6000]
    b = MO.energy(v[:6000], sp[:6000], 20.0, replace(mf, clip_k=None), cfg.env)['E']
    np.testing.assert_allclose(a[100:-100], b[100:-100], rtol=1e-6)


def test_motion_candidates_separate_states():
    """The composite separates stillness from EVERY active state; each term alone misses one of them."""
    from g5ht_analysis.sigbeh import motion as MO
    from g5ht_analysis.sigbeh.config import Config
    cfg = Config()
    t, blk, v, sp = _motion_inputs()
    lab = np.array(['quiescent', 'head only', 'forward', 'reversal'], dtype=object)[blk]     # 'reversal' = the glide
    lab[np.abs((np.arange(len(t)) % 600) - 300) > 250] = ''                                  # drop block edges
    cand = MO.candidates(v, sp, 20.0, cfg.motion, cfg.env)
    dg = MO.diagnostics(cand, lab)
    assert dg.loc['default', 'auc_min'] > 0.99 and dg.loc['default', 'order_ok']
    assert 0.3 < dg.loc['default', 'share_posture'] < 0.7
    assert dg.loc['default', 'r_posture'] > 0.5 and dg.loc['default', 'r_translation'] > 0.5
    lo = lambda n, s: np.nanmedian(cand[n]['E'][lab == s]) / np.nanmedian(cand[n]['E'][lab == 'forward'])  # noqa: E731
    assert lo('translation term alone', 'head only') < 0.15 < lo('default', 'head only')    # speed alone: head sweeps ~ still
    assert lo('posture term alone', 'reversal') < 0.3 < lo('default', 'reversal')           # posture alone: glide ~ still
    assert dg.loc['scale: mad', 'still_level'] > dg.loc['default', 'still_level'] or dg.loc['scale: mad', 'auc_min'] < 0.9
    # labels from velocity + held-out features
    vel = np.where(blk == 2, 30.0, np.where(blk == 3, -25.0, 0.0))
    feats = dict(nose_rel_speed=np.array([1.0, 30.0, 20.0, 20.0])[blk] + 0.1 * np.random.default_rng(0).standard_normal(len(t)),
                 head_curv_rate=v, body_angvel=np.full(len(t), np.nan))          # no turns planted
    L = MO.states(vel, feats, 20.0, 10.0)
    mid = np.abs((np.arange(len(t)) % 600) - 300) < 200
    for k, s in enumerate(('quiescent', 'head only', 'forward', 'reversal')):
        assert np.mean(L[mid & (blk == k)] == s) > (0.5 if s == 'quiescent' else 0.8), s   # quiescent = lowest 15 % only
        assert np.mean(blk[mid & (L == s)] == k) > 0.95, s


def test_motion_moving_bouts_and_figures():
    """'moving' bouts follow ev.move_col (motion energy when present, the v_posture envelope otherwise)."""
    import types
    from g5ht_analysis.sigbeh import config as C, events as EV, figures as F, motion as MO
    d, _ = _synthetic_worm(3, 'm1')
    n = len(d.D)
    d.D['motion'] = np.where((np.arange(n) // 40) % 2 == 0, 0.1, 1.0)          # 40 volumes still / 40 moving
    M, thr = EV.masks(d)
    assert 'motion energy' in thr['moving'] and abs(M['moving'].mean() - 0.5) < 0.1
    assert np.mean(M['moving'] == (d.D['motion'].to_numpy() > 0.5)) > 0.97
    d.cfg = d.cfg.with_(ev=dict(move_col='vpost_up'))
    assert 'v_posture' in EV.masks(d)[1]['moving']
    # the diagnostic figures on a hand-made recording
    cfg = C.Config()
    t, blk, v, sp = _motion_inputs(n=12000)
    vel = np.where(blk == 2, 30.0, np.where(blk == 3, -25.0, 0.0))
    feats = dict(nose_rel_speed=np.where(blk == 0, 1.0, 20.0) + 0.0 * t, head_curv_rate=v, body_angvel=0.01 * v)
    kin = types.SimpleNamespace(v_post=v, speed=sp / 1000.0, velocity=vel / 1000.0, fs=20.0, t=t, feats=feats,
                                vol=(np.arange(len(t)) // 10), T=len(t) // 10, t_vol=t[::10] + 0.25)
    import pandas as pd
    dd = types.SimpleNamespace(name='fake', cfg=cfg, dt=0.5, t=t[::10] + 0.25, extra=dict(kin=kin),
                               D=pd.DataFrame(dict(t=t[::10] + 0.25, speed_um=sp[::10])))
    MO.add(dd)
    assert {'motion', 'motion_inst', 'motion_post', 'motion_trans'} <= set(dd.D) and np.isfinite(dd.D['motion']).mean() > 0.95
    X = MO.explore(dd)
    assert X['diag'].loc['default', 'auc_min'] > 0.95
    import matplotlib
    matplotlib.use('Agg')
    F.motion_diagnostic(dd, X, cfg, t0=30.0, dur=60.0)
    F.motion_distributions(dd, X, cfg)
    F.motion_across(pd.concat([X['diag'].reset_index().assign(worm=w, group=g) for w, g in (('a', 'g5ht'), ('b', 'gfp'))]), cfg)


def test_ap_cycle_latency_recovers_planted_time_and_gradient():
    """Onsets planted 10 s after the trough of S; positions lag S progressively, so the latency in each position's
    own cycle shrinks along the head by that lag. Random onsets stay inside the chance band."""
    from g5ht_analysis.sigbeh import ap as AP, figures as F
    T, B, per = 4000, 6, 80.0
    t = np.arange(T) * DT
    rng = np.random.default_rng(0)
    lag = np.arange(B) * 3.0                                          # position j lags S by 3 j seconds
    S = -np.cos(2 * np.pi * t / per)                                  # troughs at t = 0, 80, ...
    K = -np.cos(2 * np.pi * (t[:, None] - lag[None]) / per) + 0.05 * rng.normal(size=(T, B))
    from scipy.signal import hilbert
    D = pd.DataFrame(dict(S=S, S_s=S, dS=np.gradient(S, DT), phase=np.angle(hilbert(S)) ))
    d = fake(D)
    d.extra['sigbeh_kymo'] = dict(K=K, x=20 + np.arange(B) * 6.5, support=np.ones(B, bool))
    trough = np.arange(2, int(T * DT / per) - 2) * per
    on = np.round((trough + 10.0 + rng.normal(0, 1.0, len(trough))) / DT).astype(int)
    r = AP.cycle_latency(d, on)
    assert abs(r['ref_median'] - 10) < 3 and r['ref_p'] < 0.05 and abs(r['ref_period'] - per) < 4
    assert np.all(np.abs(r['median'][:4] - (10 - lag[:4])) < 3.5)     # later troughs -> shorter latency
    assert (r['p'][:3] < 0.05).all() and (r['spread_p'][:3] < 0.05).all()
    assert abs(r['ref_mark'] - per / 2) < 4                           # the peak is half a cycle after the trough
    rp = AP.cycle_latency(d, on, start='peak')
    assert abs(rp['ref_median'] - (per / 2 + 10)) < 4
    rnd = np.sort(rng.choice(np.arange(200, T - 200), len(on), replace=False))
    r0 = AP.cycle_latency(d, rnd)
    assert r0['ref_spread_p'] > 0.05 and (r0['spread_p'] < 0.05).sum() <= 1
    assert len(AP.latency_table({'planted': r, 'random': r0})) == 2
    import matplotlib
    matplotlib.use('Agg')
    F.ap_cycle_latency({'planted': r, 'from the peak': rp}, d.cfg, d)


def test_ap_story_draws():
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.sigbeh import ap as AP, figures as F
    d, _ = _synthetic_worm(5, 's1')
    on = np.flatnonzero(np.diff(d.D['rev'].to_numpy()) == 1) + 1
    apc = {c: AP.cycle_tuning(d, c) for c in ('vel_um', 'speed_um')}
    det = dict(t=d.t, s=d.D['S_s'].to_numpy())
    fig = F.ap_story(d, det, apc, AP.cycle_latency(d, on), d.cfg)
    assert len(fig.axes) >= 4 + 3 + 4 + 2 * 2 + 2
    pk, pkd = AP.phase_kymo(d), AP.phase_kymo(d, deriv=True)
    assert len(F.ap_phase_kymo(d, pk, pkd, d.cfg).axes) >= 4
    sps = [AP.phase_kymo_split(d, 'reversal', relative=r) for r in (False, True)]
    assert len(F.ap_phase_kymo_split(sps, d.cfg, d).axes) >= 12
    assert len(F.ap_cycle_explain(apc, d.cfg, d).axes) >= 6
    assert len(F.ap_cycle_maps(apc, d.cfg, d).axes) >= 4
    assert len(F.ap_meeting(d, apc, AP.phase_kymo(d, cols=('vel_um', 'speed_um')), d.cfg, cols=('vel_um', 'speed_um')).axes) >= 11


def test_apstruct_finds_planted_domain_and_local_behaviour_beyond_the_common_mode():
    """K = common mode m + (positions 0-4) a shared slow signal of their own + (positions 6-8) a response to the
    behaviour 5 s earlier. Expected: a domain boundary between 4 and 5; behaviour adds to the common mode only at
    6-8, with the kernel peak at +5 s; an unrelated behaviour adds nothing anywhere."""
    import matplotlib
    matplotlib.use('Agg')
    from scipy.ndimage import gaussian_filter1d
    from g5ht_analysis.sigbeh import apstruct as AS, figures as F
    rng = np.random.default_rng(21)
    T, B, P = 3000, 12, 100.0
    t = np.arange(T) * DT
    th = 2 * np.pi * t / P + np.cumsum(rng.normal(size=T)) * 0.05
    m = np.cos(th)
    q = gaussian_filter1d(rng.normal(size=T), 30) * 15                  # the anterior domain's own slow signal
    b = gaussian_filter1d(rng.normal(size=T), 4) * 4                    # behaviour
    resp = np.roll(gaussian_filter1d(b, 2), int(5 / DT))                # the response, 5 s later
    K = np.repeat(m[:, None], B, 1) + 0.15 * rng.normal(size=(T, B))
    K[:, :5] += q[:, None]
    K[:, 6:9] += 0.8 * resp[:, None]
    D = pd.DataFrame(dict(S=m, phase=np.angle(np.exp(1j * th)), beh=b, noise=gaussian_filter1d(rng.normal(size=T), 4)))
    d = fake(D)
    d.cfg = d.cfg.with_(prep=dict(smooth_s=4.0))
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.arange(B) * 10.0, support=np.ones(B, bool))
    X = AS.explore(d, cols=('beh',), n_shift=20)
    assert 4 in X['domains']
    assert X['unique_sig'][6:9].all() and not X['unique_sig'][:6].any() and not X['unique_sig'][9:].any()
    k = X['kern']['beh'][6:9].mean(0)
    assert X['lags_s'][np.argmax(k)] == 5.0
    # residual mode 1 = the domain against the rest: a strong local signal leaks into the A-P mean, so after
    # removing it the other positions carry the domain's signal with the opposite sign
    md = X['modes'][0]
    assert len(set(np.sign(md[:5]))) == 1 and (np.sign(md[9:]) == -np.sign(md[0])).all()
    assert AS.summary(X)['positions beyond chance (any position)'] == '3/12'
    Xn = AS.explore(d, cols=('noise',), n_shift=20)
    # an unrelated behaviour can cross a 5 % chance line by chance (checked: the shift null matches the spread over
    # independent unrelated behaviours), but it stays far below a real local effect
    assert np.nanmax(Xn['unique']) < 0.3 * X['unique'][6:9].min()
    figs = F.ap_structure({'synthetic': X, 'ctrl_noise': Xn}, d.cfg)
    assert len(figs) == 3
