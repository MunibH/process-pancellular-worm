"""xworm (notebook 26): the quiet baseline recovers a known level, the timing recovers known times, the bundle
keeps every worm on its own clock, and every figure draws."""
import numpy as np
import pytest

from g5ht_analysis.apalign.mapping import ApMap
from g5ht_analysis.nralign.ring import Ring, RingMap
from g5ht_analysis.xworm import baseline as B
from g5ht_analysis.xworm import data as XD
from g5ht_analysis.xworm import latency as LT
from g5ht_analysis.xworm.config import Config

REF = {'1': 40.0, '2': 400.0}
RING = Ring(20.0, 36.0, [6, 7, 5, 6], [14, 16, 12, 15])
DT = 0.5


def _step(t, at, tau=1.0):
    return 1.0 / (1.0 + np.exp(-(t - at) / tau))


def _worm(name, cfg, what, enc=120.0, T=600, level=0.4, pre_step=None, seed=0, ring=True):
    """A made-up recording: quiet until the encounter (plus, optionally, a step ``pre_step`` s before it), columns
    60-110 respond, stored relative to a wrong R0 (factor 1 + level)."""
    rng = np.random.default_rng(seed)
    t = DT * np.arange(T)
    s = _step(t, enc + 3.0)
    if pre_step:
        s = 0.3 * _step(t, enc - pre_step) + 0.7 * s
    prof = np.zeros(166)
    prof[60:110] = 1.0
    true = s[:, None] * prof[None]                                   # R / R_quiet - 1
    K = (1 + true) * (1 + level) - 1 + rng.normal(0, 0.01, (T, 166))
    K[:, :10] = np.nan                                               # invalid columns
    K[5] = np.nan                                                    # a bad frame
    out = {'worm': name, 't': t, 't_enc': enc, 'K': K, 'apmap': ApMap.identity(REF, name), 'img': None, 'sec': None,
           'ringmap': None, 'true': true}
    if 'apdv' in what:
        out['img'] = np.repeat(K[:, None, :], 66, axis=1).astype(np.float32)
    if 'ring' in what and ring:
        out['sec'] = ((1 + s[:, None, None] * np.ones((1, 39, 66))) * (1 + level) - 1).astype(np.float32)
        out['ringmap'] = RingMap.identity(RING, name)
    return out


WORMS = {'a': dict(enc=120.0, T=600, seed=1), 'b': dict(enc=100.0, T=480, seed=2, pre_step=30.0),
         'c': dict(enc=200.0, T=700, seed=3, ring=False), 'd': dict(enc=90.0, T=500, seed=4)}


def _raw(name, cfg, what):
    return _worm(name, cfg, what, **WORMS[name])


@pytest.fixture(scope='module')
def bundle():
    return XD.load(Config(), names=list(WORMS), raw_fn=_raw, verbose=False)


def test_moving_mean_and_smooth_ignore_gaps():
    x = np.arange(10.0)
    x[3] = np.nan
    m = B.moving_mean(x, 4)
    assert m.shape == (7,) and np.isclose(m[0], np.mean([0, 1, 2])) and np.isclose(m[4], 5.5)
    assert np.isnan(B.moving_mean(np.full(6, np.nan), 3)).all()
    s = B.smooth(x, 3)
    assert s.shape == x.shape and np.isclose(s[3], 3.0) and np.isclose(s[0], 0.5)
    X = np.stack([x, 2 * x], axis=1)
    assert np.allclose(B.smooth(X, 3)[:, 1], 2 * s, equal_nan=True)


def test_quiet_window_finds_the_low_stretch_and_rebase_recovers_the_true_signal():
    cfg = Config()
    r = _worm('w', cfg, ('ap',), enc=150.0, T=700, level=0.4, pre_step=60.0)
    t = r['t'] - r['t_enc']
    win = B.quiet_window(np.nanmean(r['K'], axis=1), t, cfg)
    assert win['how'] == 'quiet' and win['t1'] < -60 + 5                      # before the pre-encounter step
    assert win['t0'] >= t[0] + cfg.baseline.skip_start_s - DT
    rb = B.rebase(r['K'], t, cfg, win)
    ok = np.isfinite(rb['X'])
    assert not ok[:, :10].any() and not ok[5].any()                          # invalid stays invalid
    assert np.abs(rb['X'][ok] - r['true'][ok]).max() < 0.06                  # the wrong R0 is gone
    assert np.allclose(rb['b'][10:], 0.4, atol=0.01)
    # the product baseline keeps the data; a hand-set window is used as given; a window with no data raises
    same = B.rebase(r['K'], t, Config().with_(baseline=dict(method='product')), win)
    assert np.allclose(same['X'], r['K'], equal_nan=True)
    hand = Config().with_(baseline=dict(windows={'w': (-140.0, -100.0)}))
    w2 = B.quiet_window(np.nanmean(r['K'], axis=1), t, hand, 'w')
    assert w2['how'] == 'by hand' and abs(w2['t0'] + 140) <= DT and abs(w2['t1'] + 100) <= 2 * DT
    with pytest.raises(ValueError):
        B.quiet_window(np.nanmean(r['K'], axis=1), t, Config().with_(baseline=dict(windows={'w': (-900, -800)})), 'w')


def test_rebase_per_pixel_reads_noisy_pixels_high_and_per_worm_does_not():
    rng = np.random.default_rng(0)
    t = DT * np.arange(-400, 100)
    X = rng.normal(0, 0.2, (len(t), 300))                                    # pure noise around 0
    cfg = Config()
    win = B.quiet_window(X.mean(1), t, cfg)
    worm = B.rebase(X, t, cfg, win)['X']
    pix = B.rebase(X, t, cfg.with_(baseline=dict(per='pixel', pct=0.0)), win)['X']
    assert abs(np.nanmean(worm)) < 0.02 and np.nanmean(pix) > 0.05


def test_extra_lowpass_removes_fast_wiggles_and_does_not_pull_the_response_backward():
    t = DT * np.arange(-600, 200)
    step = np.where(t >= -1.0, 1.0, 0.0)                                     # the response starts 1 s early
    wiggle = 0.2 * np.sin(2 * np.pi * 0.15 * t)                              # movement-like, 0.15 Hz
    X = np.stack([step + wiggle, step + wiggle], axis=1)
    X[100:104, 1] = np.nan                                                   # a gap
    cfg = Config()
    Y = B.lowpass(X, t, cfg)
    quiet = (t > -250) & (t < -30)
    assert np.nanstd(Y[quiet, 0]) < 0.1 * np.nanstd(X[quiet, 0])             # the wiggle is gone
    assert np.abs(Y[(t > -30) & (t < -cfg.filter.guard_s), 0]).max() < 0.08  # no ramp into the encounter
    assert np.allclose(Y[t >= -cfg.filter.guard_s], X[t >= -cfg.filter.guard_s])   # untouched from the guard on
    assert np.isnan(Y[100:104, 1]).all() and np.isfinite(Y[104:110, 1]).all()
    leak = B.lowpass(X, t, cfg.with_(filter=dict(where='all')))
    assert leak[(t > -8) & (t < -3), 0].max() > 0.1                          # what 'pre' protects against
    assert B.lowpass(X, t, cfg.with_(filter=dict(lowpass_hz=0.0))) is X or \
        np.array_equal(B.lowpass(X, t, cfg.with_(filter=dict(lowpass_hz=0.0))), X, equal_nan=True)
    with pytest.raises(ValueError):
        B.lowpass(X, t, cfg.with_(filter=dict(where='nope')))


def test_quiet_window_may_lie_after_the_encounter_when_asked():
    t = DT * np.arange(-200, 800)
    g = np.where(t < 0, 1.0, np.where(t < 150, 2.0, 0.2))                    # active from the start, quiet late
    pre = B.quiet_window(g, t, Config())
    late = B.quiet_window(g, t, Config().with_(baseline=dict(scope='all', pct=0.0)))
    assert pre['t1'] < 0 and late['t0'] >= 150
    with pytest.raises(ValueError):
        B.quiet_window(g, t, Config().with_(baseline=dict(scope='nope')))


def test_short_pre_encounter_period_uses_all_of_it_and_none_gives_nan():
    cfg = Config()
    t = DT * np.arange(-30, 200)                                             # 15 s before the encounter
    g = np.where(t > 0, 1.0, 0.0)
    w = B.quiet_window(g, t, cfg)
    assert w['how'] == 'short' and w['t1'] < 0
    t2 = DT * np.arange(0, 100)                                              # recording starts at the encounter
    w2 = B.quiet_window(np.ones(len(t2)), t2, cfg)
    assert w2['how'] == 'none'
    assert np.isnan(B.rebase(np.ones((len(t2), 3)), t2, cfg, w2)['X']).all()


def test_timing_recovers_known_times_and_flat_traces_do_not_respond():
    from g5ht_analysis.xworm.figures import demo_traces
    cfg = Config()
    d = demo_traces(cfg, seed=3)
    r = LT.times(d['X'], d['t'], cfg)
    by = dict(zip(d['names'], range(len(d['names']))))
    for name, tr in d['truth'].items():
        k = by[name]
        if name == 'no response':
            assert not r['responds'][k] and np.isnan(r['t50'][k]) and np.isnan(r['t_on'][k])
            continue
        assert r['responds'][k]
        assert abs(r['t50'][k] - tr['t50']) < 5.0          # a slow noisy ramp is timed a few s late
        assert abs(r['t_on'][k] - tr['t_on']) < 8.0
        assert abs(r['pre_ratio'][k] - tr['pre']) < 0.12
    k = by['early step (-90 s) + step']
    assert r['t_on'][k] < -60 < 0 < r['t50'][k] + 3 and r['occ'][k] > 0.2     # two different times
    assert r['occ'][by['step at the encounter']] < 0.05
    assert r['rise'][by['ramp from -40 s']] > 3 * r['rise'][by['step at the encounter']]
    assert LT.times(d['X'], d['t'], cfg.with_(latency=dict(search_from_s=-20.0)))['t_on'][k] >= -20.0


def test_bin_space_realign_and_pool():
    X = np.arange(2 * 3 * 4 * 6, dtype=float).reshape(2, 3, 4, 6)
    Y = LT.bin_space(X, (2, 3))
    assert Y.shape == (2, 3, 2, 2) and np.isclose(Y[0, 0, 0, 0], X[0, 0, :2, :3].mean())
    assert np.allclose(LT.bin_axis(np.arange(7.0), 3), [1.0, 4.0])
    Z = X.copy()
    Z[0, 0, 0, 0] = np.nan
    assert np.isclose(LT.bin_space(Z, (2, 3))[0, 0, 0, 0], np.nanmean(Z[0, 0, :2, :3]))
    t = DT * np.arange(-20, 21)
    S = np.stack([np.where(t >= -5, 1.0, 0.0), np.where(t >= 3, 1.0, 0.0), np.zeros(len(t))])[..., None]
    R, tn = LT.realign(S, t, [-5.0, 3.0, np.nan], span=(-2.0, 2.0))
    assert np.allclose(R[0], R[1]) and np.isnan(R[2]).all() and np.isclose(tn[len(tn) // 2], 0)
    assert R[0, tn < 0, 0].max() == 0 and R[0, tn >= 0, 0].min() == 1
    M = {k: np.full((4, 2), np.nan) for k in LT.KEYS}
    M['amp'][:] = 1.0
    M['responds'] = np.array([[1, 1], [1, 0], [1, 0], [0, 0]], bool)
    M['t50'] = np.where(M['responds'], [[1.0, 9.0], [2.0, 9.0], [3.0, 9.0], [9.0, 9.0]], np.nan)
    M['t_on'] = np.where(M['responds'], -1.0, np.nan)
    M['a_pre'][:] = 0.2
    M['level'][:] = 0.1
    P = LT.pool(M, {'avg': np.ones(4, bool), 'cfg': Config()}, min_worms=3)
    assert P['t50'][0] == 2.0 and np.isnan(P['t50'][1])                       # one responder is not a median
    assert np.allclose(P['frac_resp'], [0.75, 0.25]) and np.allclose(P['frac_pre'], [0.75, 0.25])
    assert np.allclose(P['frac_on'], 1.0)


def test_judge_applies_the_decision_and_flags_the_unsure():
    cfg = Config()
    assert XD.judge('usable', {}, False, True, True, cfg) == (True, True, '', '')
    assert XD.judge('not_usable', {}, False, True, True, cfg)[0] is False
    assert XD.judge('usable', {'signal': False}, False, True, True, cfg)[0] is False
    assert XD.judge('usable', {'pumping': False}, False, True, True, cfg)[0] is True     # not an aspect we need
    used, avg, flag, _ = XD.judge('unsure', {}, False, True, True, cfg)
    assert used and avg and flag == 'unsure'
    assert XD.judge(None, {}, False, True, True, cfg)[2] == 'not reviewed'
    assert XD.judge('unsure', {}, False, True, True, cfg.with_(load=dict(average_unsure=False)))[:2] == (True, False)
    assert XD.judge('unsure', {}, False, True, True, cfg.with_(load=dict(include_unsure=False)))[0] is False
    assert 'older' in XD.judge('usable', {}, True, True, True, cfg)[2]
    assert XD.judge('usable', {}, False, False, True, cfg)[0] is False        # no A-P map
    assert XD.judge('usable', {}, False, True, False, cfg)[0] is False        # no encounter
    assert XD.judge('not_usable', {}, False, True, True, cfg.with_(load=dict(use_decision=False)))[0] is True


def test_bundle_keeps_each_worm_on_its_own_clock(bundle):
    D = bundle
    W, Tg = len(WORMS), len(D['t'])
    assert D['names'] == list(WORMS) and D['ap'].shape == (W, Tg, 166)
    assert D['apdv'].shape == (W, Tg, 66, 166) and D['sec'].shape == (W, Tg, 39, 66)
    assert D['polar'].shape[:2] == (W, Tg) and D['zones'].shape == (W, Tg, 3) and D['sect'].shape == (W, Tg, 4)
    assert np.isclose(D['t'][np.argmin(np.abs(D['t']))], 0) and np.isclose(D['t'][0], -200.0)   # longest worm
    for i, (w, kw) in enumerate(WORMS.items()):
        t = D['t']
        inside = (t >= -kw['enc']) & (t <= DT * (kw['T'] - 1) - kw['enc'])
        outside = (t < -kw['enc'] - DT) | (t > DT * (kw['T'] - 1) - kw['enc'] + DT)
        assert np.isnan(D['ap'][i][outside]).all()                           # nothing outside its recording
        assert np.isfinite(D['ap'][i][inside][:, 80]).mean() > 0.97
        assert np.allclose(D['cover'][i], [-kw['enc'], DT * (kw['T'] - 1) - kw['enc']])
        late = (t > 20) & inside
        assert abs(np.nanmean(D['ap'][i][late][:, 70:100]) - 1.0) < 0.05     # response size 1 after re-basing
        assert abs(np.nanmean(D['ap'][i][(t < -40) & inside][:, 70:100])) < 0.05
    assert list(D['has_ring']) == [True, True, False, True] and np.isnan(D['sec'][2]).all()
    assert np.allclose(D['amp'], 1.0, atol=0.06)
    sub = XD.sub(D, ['b', 'd'])
    assert sub['names'] == ['b', 'd'] and sub['ap'].shape[0] == 2 and len(sub['win']) == 2
    scaled = XD.load(Config().with_(scale=dict(how='worm_amp')), what=('ap',), names=['a', 'b'], raw_fn=_raw,
                     verbose=False)
    assert scaled['scaled'] and 'apdv' not in scaled and 'sec' not in scaled
    with pytest.raises(KeyError):
        Config().with_(baseline=dict(nope=1))


def test_latency_of_the_bundle_finds_the_worm_with_the_early_step(bundle):
    D = bundle
    A = LT.run(D, 'ap')
    assert A['X'].shape[-1] == 166 // 3 and len(A['axes'][0][0]) == 166 // 3
    resp = A['M']['responds']
    assert resp[:, 22:35].all() and not resp[:, 40:].any()                   # columns 60-110 respond, others not
    t_on = np.nanmedian(A['M']['t_on'][:, 22:35], axis=1)
    assert t_on[1] < -20 and (t_on[[0, 2, 3]] > -3).all()                    # worm b steps 30 s early
    assert np.all(np.abs(np.nanmedian(A['M']['t50'][:, 22:35], axis=1) - 3.0) < 2.5)
    assert np.nanmax(A['P']['frac_pre'][22:35]) == 0.25
    for what in ('apdv', 'sec', 'polar', 'ang', 'rad', 'zones', 'sect', 'g'):
        a = LT.run(D, what)
        assert a['M']['t50'].shape[0] == len(D['names']) and a['M']['t50'].shape[1:] == a['X'].shape[2:]


def test_every_figure_draws(bundle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from g5ht_analysis.xworm import figures as F
    D = bundle
    figs = [F.fig_coverage(D), F.fig_baseline(D), F.fig_latency_demo(D['cfg']), F.fig_onset_gallery(D),
            F.fig_onset_summary(D), F.fig_traces(D, 'g'), F.fig_traces(D, 'zones'), F.fig_traces(D, 'sect'),
            F.fig_traces(D, 'regions')]
    for what in ('ap', 'ang', 'rad'):
        figs += [F.fig_kymo(D, 'a', what), F.fig_kymo_grid(D, what), F.fig_kymo_mean(D, what, scale='worm_amp')]
        A = LT.run(D, what)
        figs += [F.fig_latency_check(D, A), F.fig_latency_profiles(D, A), F.fig_latency_worms(D, A, 't50')]
    shift = F.onset_table(D)['t_on'].to_numpy()
    for what in ('apdv', 'sec', 'polar'):
        A = LT.run(D, what)
        figs += [F.fig_windows(D, what), F.fig_windows_grid(D, what), F.fig_latency_maps(D, A),
                 F.fig_latency_worms(D, A, 'a_pre'), F.fig_relative(D, A, shift)]
    figs += [F.fig_realigned(D, shift, 'ap'), F.fig_realigned(D, shift, 'ang'), F.fig_relative(D, LT.run(D, 'ap'), shift)]
    figs += [F.fig_filter(D), F.fig_absolute(D)]                             # no R0 in the made-up worms: a note
    assert F.absolute(D) == {} and len(F.absolute_table(D)) == 0
    Ds = dict(D, cfg=D['cfg'].with_(style=dict(signed=True)))
    figs += [F.fig_kymo_mean(Ds), F.fig_windows(Ds, 'sec'), F.fig_latency_maps(Ds, LT.run(Ds, 'polar'))]
    assert F._lo(D['cfg'], 2.0) == 0.0 and F._lo(Ds['cfg'], 2.0) == -2.0
    assert F._lat_style('t50', D['cfg'], (-20.0, 30.0))[1:] == (-30.0, 30.0)  # the encounter in the middle
    assert all(f is not None for f in figs)
    with pytest.raises(KeyError):
        F.fig_kymo(D, 'nobody')
    plt.close('all')


# ----------------------------------------------------------------------------- signal vs behaviour (sections 11-13)
@pytest.fixture(scope='module')
def beh_bundle():
    from g5ht_analysis.xworm import behavior as BH
    names, raw_fn, beh_fn, truth = BH.synthetic(n=8, seed=3)
    cfg = Config().with_(beh=dict(n_shift=100, n_shift_fit=10, n_perm=500))
    Bh = BH.load(cfg, names=names, ctrl=[], raw_fn=raw_fn, beh_fn=beh_fn, verbose=False)
    return Bh, truth


def test_stages_remove_a_delayed_common_component_and_keep_a_local_signal(beh_bundle):
    Bh, truth = beh_bundle
    x = Bh['x']
    local = (x >= truth['local_um'][0] - 3) & (x <= truth['local_um'][1] + 3)
    far = ~local & (np.abs(x - np.mean(truth['local_um'])) > 25) & np.isfinite(Bh['recs'][0]['st']['share1'])
    for r in Bh['recs']:
        st = r['st']
        assert np.nanmedian(st['share1'][far]) > 0.93                      # delays allowed: almost all of it is common
        assert np.nanmedian(st['share1'][far]) > np.nanmedian(st['share0'][far])    # the same moment leaves the delay
        assert np.nanmin(st['share1'][local]) < np.nanmedian(st['share1'][far]) - 0.05   # the local signal is not common
        d = st['delay_s']
        ends = np.r_[d[far][:3], d[far][-3:]]
        assert np.nanmean(ends) - np.nanmin(d) > 0.5 * truth['max_delay_s'] * 0.6   # the ends are later than the middle
        assert set(r['X']) == {'raw', 'zero', 'lag'} and r['cycles'] > 4


def test_phase_tuning_survives_the_lag_stage_only_where_the_signal_is_local(beh_bundle):
    from g5ht_analysis.xworm import behavior as BH
    Bh, truth = beh_bundle
    x = Bh['x']
    core = (x >= truth['local_um'][0]) & (x <= truth['local_um'][1])
    far = np.abs(x - np.mean(truth['local_um'])) > 25
    raw = BH.pool_tuning(Bh, 'main', 'raw', 'velocity')
    assert np.nanmin(raw['frac_sig'][far]) > 0.7 and raw['agree'][far & np.isfinite(raw['stat'])].all()
    zero = BH.pool_tuning(Bh, 'main', 'zero', 'velocity')
    assert np.nanmax(zero['frac_sig']) > 0.7                              # a delay leaves a residual locked to the cycle
    lag = BH.pool_tuning(Bh, 'main', 'lag', 'velocity')
    assert np.nanmax(lag['frac_sig']) <= 0.25 and np.nanmedian(lag['eff']) < 0.7
    mot = BH.pool_tuning(Bh, 'main', 'lag', 'motion')
    assert np.nanmax(mot['frac_sig'][core]) > 0.7 and np.nanmax(mot['frac_sig'][far]) <= 0.25
    one = BH.pool_tuning(Bh, 'main', 'raw', 'velocity', 'one')
    assert one['mean'].shape == (8, 1, Bh['cfg'].beh.phase_bins) and one['agree'][0]
    pk = BH.pool_phase_kymo(Bh, 'main', 'raw')
    ahead = np.nanmedian(pk['ahead_s'], 0)
    assert ahead[np.argmin(np.abs(x - 90))] - np.nanmean(ahead[far][-3:]) > 2.0     # the middle peaks first


def test_encoding_finds_behaviour_beyond_the_common_component_only_at_the_local_place(beh_bundle):
    from g5ht_analysis.xworm import behavior as BH
    Bh, truth = beh_bundle
    x = Bh['x']
    core = (x >= truth['local_um'][0]) & (x <= truth['local_um'][1])
    far = np.abs(x - np.mean(truth['local_um'])) > 25
    e = BH.pool_encode(Bh, 'main')
    assert np.nanmedian(e['unique'][:, core]) > 0.08 and e['sig'][:, core].mean() > 0.7
    assert abs(np.nanmedian(e['unique'][:, far])) < 0.02 and e['sig'][:, far].mean() < 0.15
    assert np.nanmedian(e['r2_m'][:, far]) > 0.85
    xc = BH.pool_xcorr(Bh, 'main', 'lag', 'motion')
    assert xc['sig'][core].any() and xc['sig'][far].mean() < 0.05
    tr = BH.pool_triggered(Bh, 'main', 'raw')
    assert (tr['n'] >= 3).all() and tr['map'].shape == (len(tr['lags']), len(x))


def test_signflip_finds_a_planted_mean_and_nothing_in_noise():
    from g5ht_analysis.xworm import behavior as BH
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (12, 6, 10))
    X[:, 2, 3] += 4.0
    X[:2, 0, 0] = np.nan
    sf = BH.signflip(X, 500, 3)
    assert sf['sig'][2, 3] and sf['sig'].sum() <= 2 and sf['n'][0, 0] == 10
    assert not BH.signflip(X[:2], 100, 3)['sig'].any()                     # fewer than min_worms: nothing is tested


def test_behaviour_bundle_lists_who_is_left_out_and_every_figure_draws(beh_bundle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from g5ht_analysis.xworm import behavior as BH
    from g5ht_analysis.xworm import behfig as BF
    Bh, _ = beh_bundle
    names, raw_fn, beh_fn, _ = BH.synthetic(n=2, seed=5, T=300)            # 150 s recordings: too short
    short = BH.load(Bh['cfg'], names=names, ctrl=[], raw_fn=raw_fn, beh_fn=beh_fn, verbose=False)
    assert not short['recs'] and (~short['status']['used']).all() and short['status']['why'].str.len().min() > 0
    assert len(BH.summary(Bh)) == 8
    w = Bh['names'][0]
    figs = [BF.fig_beh_windows(Bh), BF.fig_beh_example(Bh, w), BF.fig_phase_curves(Bh), BF.fig_stages(Bh, w),
            BF.fig_common(Bh), BF.fig_phase_maps(Bh, 'velocity'), BF.fig_phase_maps(Bh, 'motion', stages=('raw', 'lag')),
            BF.fig_phase_worms(Bh, 'velocity', 'lag'), BF.fig_phase_kymo(Bh), BF.fig_xcorr(Bh, 'motion'),
            BF.fig_encode(Bh), BF.fig_rev_triggered(Bh), BF.fig_beh_windows(short), BF.fig_phase_maps(short),
            BF.fig_encode(short)]
    assert all(f is not None for f in figs)
    plt.close('all')


# ----------------------------------------------------------------------------- the slow cycles themselves (section 14)
OSC_EDGES = [('a', 10.0, 50.0), ('b', 50.0, 80.0), ('c', 80.0, 100.0), ('d', 120.0, 150.0), ('e', 150.0, 178.0)]


def test_osc_tools_on_signals_with_a_known_answer():
    from g5ht_analysis.xworm import osc as OS
    rng = np.random.default_rng(0)
    dt, T = 0.5, 1600
    t = np.arange(T) * dt
    sine = np.sin(2 * np.pi * t / 100.0)
    rhy, per = OS.acf_peak(np.column_stack([sine, np.cumsum(rng.normal(0, 1, T))]), dt, 375.0)
    assert rhy[0] > 0.9 and abs(per[0] - 100.0) < 3 and not rhy[1] > 0.9      # a clock, and a drift that is not one
    A = rng.normal(0, 1, (T, 3))
    A[100:140, 1] = np.nan
    r = OS.pcorr(A, A)
    ok = np.isfinite(A[:, 1])
    assert np.allclose(np.diag(r), 1) and abs(r[0, 1] - np.corrcoef(A[ok, 0], A[ok, 1])[0, 1]) < 1e-9
    late = np.roll(sine, 20)                                                   # 10 s later
    xc = OS.lagged(sine[:, None], late[:, None], np.arange(-60, 61))[:, 0, 0]
    assert abs((np.argmax(xc) - 60) * dt - 10.0) < 1.0
    y = OS.detrend(np.where(np.arange(T) % 97 < 5, np.nan, np.cumsum(rng.normal(0, 1, T)) + 0.01 * np.arange(T)))
    sur = OS.surrogates(y, 30, rng)
    assert sur.shape == (T, 30) and (np.isnan(sur[:, 0]) == np.isnan(y)).all()
    assert 0.5 < np.nanstd(sur) / np.nanstd(y) < 2.0


def test_osc_places_lock_and_the_ends_come_after_the_middle(beh_bundle):
    from g5ht_analysis.xworm import osc as OS
    Bh, truth = beh_bundle
    for kind, edges in (('pos', None), ('reg', OSC_EDGES)):
        U = OS.units(Bh, kind, edges=edges)
        assert len(U['recs']) == len(Bh['recs']) and U['recs'][0]['X'].shape[1] == len(U['labels'])
        x = U['x']
        far = np.abs(x - np.mean(truth['local_um'])) > 25
        mid, end = int(np.argmin(np.abs(x - 90))), int(np.flatnonzero(far)[-1])
        P = OS.pool_pairs(U)
        assert np.nanmedian(P['mean']['plv'][np.ix_(far, far)]) > 0.8
        assert np.nanmedian(P['frac_lock'][np.ix_(far, far)]) > 0.7
        assert P['mean']['lag_s'][mid, end] > 1.0 and P['mean']['xc_lag'][mid, end] > 1.0     # the middle is earlier
        assert np.allclose(P['mean']['lag_s'][mid, end], -P['mean']['lag_s'][end, mid])
        M = OS.pool_measures(U)
        assert M['amp'].shape == (len(Bh['recs']), len(x)) and np.nanmin(M['amp'][:, far]) > 0
        assert np.nanmedian(M['lock'][:, far]) > 0.8 and np.nanmedian(M['lead_s'][:, mid] - M['lead_s'][:, end]) > 1.0
        assert abs(np.nansum(M['spec'][0, mid]) - 1) < 1e-6
        d = OS.distance(U, 'main', 'plv')
        assert d['per_worm'].shape[0] == len(Bh['recs'])
        assert len(OS.summary(U)) == len(Bh['recs'])
        assert not len(OS.pool_measures(U, 'ctrl')['names']) and not len(OS.pool_pairs(U, 'ctrl')['names'])


def test_osc_figures_draw(beh_bundle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from g5ht_analysis.xworm import osc as OS
    from g5ht_analysis.xworm import oscfig as OF
    Bh, _ = beh_bundle
    w = Bh['names'][0]
    for kind, edges in (('pos', None), ('reg', OSC_EDGES)):
        U = OS.units(Bh, kind, edges=edges)
        figs = [OF.fig_osc_example(U, w), OF.fig_osc_traces(U, w), OF.fig_osc_spectra(U), OF.fig_osc_profiles(U),
                OF.fig_osc_matrices(U), OF.fig_osc_delays(U), OF.fig_osc_distance(U), OF.fig_osc_worms(U, 'lag_s')]
        assert all(f is not None for f in figs)
        plt.close('all')


def test_single_cycles_find_a_large_long_first_cycle():
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.xworm import osc as OS
    from g5ht_analysis.xworm import oscfig as OF
    cfg = Config()
    dt = 0.5
    t = np.arange(-30, 500, dt)
    rng = np.random.default_rng(0)
    recs = []
    for i in range(6):
        y = np.where((t > 0) & (t < 120), 2.0 * np.sin(np.pi * t / 120.0), 0.0)             # first: 120 s, size 2
        y = y + np.where(t >= 120, 0.25 * (1 - np.cos(2 * np.pi * (t - 120) / 60.0)), 0.0)   # later: 60 s, size 0.5
        recs.append({'worm': f'w{i}', 'ctrl': False, 't': t, 'g': y + rng.normal(0, 0.02, len(t)), 'dt': dt})
    C = OS.cycles({'recs': recs, 'cfg': cfg})
    tb = C['table']
    first = tb[tb['first']]
    assert len(first) == 6 and (first['k'] == 1).all()
    assert np.allclose(first['amp'], 2.0, atol=0.15) and np.allclose(first['duration_s'], 120, atol=15)
    later = tb[~tb['first'] & tb['duration_s'].notna()]
    assert abs(later['amp'].median() - 0.5) < 0.08 and abs(later['duration_s'].median() - 60) < 4
    fl = OS.first_vs_later(C, 'amp')
    assert (fl['first'] > fl['later']).all() and OS.paired_p(fl['first'] - fl['later']) < 0.05
    assert OF.fig_cycles(C) is not None and OF.fig_cycle_traces(C) is not None
    assert OF.fig_cycles({**C, 'table': tb.iloc[:0]}) is not None
