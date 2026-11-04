"""Synthetic tests of the genotype-group comparison helpers (no data files)."""
import numpy as np
import pandas as pd

from g5ht_analysis.behavior import groups as gp


def test_genotype_group():
    assert gp.genotype_group('date-20260610_strain-ISg5HT_condition-starvedpatch_worm011.nd2') == 'IS-WT'
    assert gp.genotype_group('date-20260624_strain-ISg5HT-ADFT_condition-starvedpatch_worm001.nd2') == 'IS-ADF-TeTx'
    assert gp.genotype_group('date-20260220_strain-ISg5HT-NSM-TeTx_condition-starvedpatch_worm008.nd2') == 'IS-NSM-TeTx'
    assert gp.genotype_group('date-20260714_strain-EXg5HT-NSMT_condition_starvedpatch_worm001.nd2') == 'EX-NSM-TeTx'
    assert gp.genotype_group('date-20260904_strain-EXg5HT-mod5_condition-fedpatch_worm003') == 'EX-mod5'
    assert gp.genotype_group('date-20260925_strain-gfprfp_condition-starvedpatch_worm001.nd2') == 'GFP-control'


def test_resample_blanks_gaps_and_edges():
    t = np.arange(0, 20, 0.5)
    y = np.sin(t)
    y[10:20] = np.nan                       # a 5 s gap
    grid = np.arange(-5, 25, 0.5)
    out = gp.resample_to_grid(t, y, grid, max_gap=2.0)
    assert np.isnan(out[grid < 0]).all() and np.isnan(out[grid > 19.5]).all()
    inside_gap = (grid > 5) & (grid < 10)
    assert np.isnan(out[inside_gap]).all()
    ok = (grid >= 0) & (grid <= 4.5)
    np.testing.assert_allclose(out[ok], np.sin(grid[ok]))


def _rec(name, group, enc_t, T=200, dt=0.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) * dt
    dR = np.where(t >= enc_t, 0.3, 0.0) + 0.02 * rng.standard_normal(T)
    nose = np.c_[np.linspace(3.0, 0.0, T), np.zeros(T)]       # straight approach, 3 mm away at t = 0
    enc_row = int(round(enc_t / dt))
    nose[enc_row:] = nose[enc_row]
    vel = np.where(t < enc_t, 0.03, 0.0) + 0.001 * rng.standard_normal(T)
    return dict(name=name, nd2='', group=group, roi='nerve_ring', t_s=t, dR=dR, frame_ok=np.ones(T, bool),
                encounter_row=enc_row, encounter_time=enc_t, velocity=vel, reversal=(vel < 0).astype(float), nose_mm=nose)


def test_align_and_ci():
    recs = {f'a{i}': _rec(f'a{i}', 'IS-WT', 20 + 5 * i, seed=i) for i in range(4)}
    recs.update({f'b{i}': _rec(f'b{i}', 'EX-WT', 30, seed=10 + i) for i in range(3)})
    grid, G = gp.align_groups(recs, window_pre=10, window_post=30)
    assert set(G) == {'IS-WT', 'EX-WT'} and G['IS-WT'].shape == (4, grid.size)
    mean, sem, ci, n = gp.mean_ci(G['IS-WT'])
    post, pre = grid > 2, grid < -2
    assert np.nanmean(mean[post]) > 0.25 and abs(np.nanmean(mean[pre])) < 0.05
    assert (n[post & (grid < 25)] == 4).all() and np.all(ci[post & (grid < 25)] > 0)
    y, popt = gp.smooth_and_debleach(grid, mean)
    assert y.shape == grid.shape and np.isfinite(y[post]).all()


def test_distance_binning():
    recs = {f'a{i}': _rec(f'a{i}', 'IS-WT', 40, seed=i) for i in range(3)}
    dist = gp.load_distance(recs)
    assert len(dist) == 3
    d = dist['a0']['dist']
    assert d[dist['a0']['encounter_row']] < 0.05 and d[0] > 1.0      # food = nan-mean of +-2 volumes around the encounter
    centres, tab = gp.distance_table(dist, dist_bin=0.5, dist_max=3.0)
    arr = tab['velocity']['IS-WT']
    assert arr.shape == (3, centres.size)
    assert np.nanmean(arr) > 0.02                           # forward approach
    assert np.nanmax(tab['reversal']['IS-WT']) <= 1.0
    t = gp.summary_table(recs)
    assert set(t.columns) >= {'group', 'encounter_s', 'nir'} and t['nir'].all()


def test_load_distance_fills_missing_reversal_from_velocity():
    r = _rec('a0', 'IS-WT', 40)
    r['velocity'][10:15] = -0.02
    r['reversal'] = np.full(r['t_s'].size, np.nan)               # no beh_reversal in the zarr
    d = gp.load_distance({'a0': r})['a0']
    pre = d['reversal'][:d['encounter_row']]                     # after the encounter v ~ 0 +- noise
    assert np.all(d['reversal'][10:15] == 1) and np.nanmean(pre) < 0.1


# ----------------------------------------------------------------------------- approach.py (ROI_signal_time_dist port)
from g5ht_analysis.behavior import approach as ap   # noqa: E402


def test_reversal_mask_runs_and_nan():
    v = np.array([0.1, -0.1, -0.1, 0.1, -0.1, np.nan, -0.1, -0.1, -0.1, 0.1])
    np.testing.assert_array_equal(ap.reversal_mask(v, 1), [0, 1, 1, 0, 1, np.nan, 1, 1, 1, 0])
    np.testing.assert_array_equal(ap.reversal_mask(v, 3), [0, 0, 0, 0, 0, np.nan, 1, 1, 1, 0])


def test_signed_velocity_forward_and_backward():
    t = np.arange(50) * 0.5
    x = 0.04 * t                                             # 0.04 mm/s along +x
    pos = {'metacorpus': np.c_[x, np.zeros_like(x)], 'nose': np.c_[x + 0.1, np.zeros_like(x)],
           'grinder': np.c_[x - 0.1, np.zeros_like(x)]}
    v = ap.signed_velocity(pos, t)
    np.testing.assert_allclose(v[2:-2], 0.04)
    assert np.isnan(v[:2]).all() and np.isnan(v[-2:]).all()
    back = dict(pos, nose=pos['grinder'], grinder=pos['nose'])   # facing -x: same motion is a reversal
    np.testing.assert_allclose(ap.signed_velocity(back, t)[2:-2], -0.04)


def _sensor(n=3, T=400, dt=0.533, seed=0):
    out = {}
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        t = np.arange(T) * dt
        enc = 300
        dist = np.r_[np.linspace(4.0, 0.0, enc + 1), np.zeros(T - enc - 1)]
        vel = 0.03 + 0.03 * rng.standard_normal(T)
        out[f'w{i}'] = dict(name=f'w{i}', time_sec=t, encounter_row=enc, encounter_time=t[enc], dist=dist, vel=vel,
                            reversal=ap.reversal_mask(vel), pump=np.where(t > t[enc], 4.0, 2.0) if i < 2 else np.full(T, np.nan),
                            t_pump_rel=t - t[enc])
    return out


def test_old_hand_edits_only_with_flag():
    S = _sensor()
    c, arr, mean, sem = ap.sensor_distance_table(S, 'reversal')
    _, arr_h, mean_h, sem_h = ap.sensor_distance_table(S, 'reversal', old_hand_edits=True)
    np.testing.assert_allclose(arr_h[:, 10:], arr[:, 10:])
    np.testing.assert_allclose(arr_h[:, :10], arr[:, :10] / 3)
    np.testing.assert_allclose(mean_h[:10], mean[:10] / 6)
    np.testing.assert_allclose(mean_h[10:], mean[10:], equal_nan=True)
    _, _, mv, _ = ap.sensor_distance_table(S, 'vel', old_hand_edits=True)       # velocity never edited
    np.testing.assert_allclose(mv, ap.sensor_distance_table(S, 'vel')[2], equal_nan=True)


def test_pumping_aligned_and_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = _sensor()
    grid, P = ap.pumping_aligned(S, 50, 50)
    assert set(P) == {'w0', 'w1'}                              # w2 has no pumps.csv
    assert np.nanmean(P['w0'][grid > 5]) == 4.0 and np.nanmean(P['w0'][grid < -5]) == 2.0
    _, arr, mean, _ = ap.sensor_distance_table(ap._pump_worms(S), 'pump')
    assert arr.shape[0] == 2 and np.allclose(mean[np.isfinite(mean)], 2.0)
    for f in (ap.fig_sensor_vs_distance(S), ap.fig_sensor_vs_distance(S, old_hand_edits=True),
              ap.fig_pumping_vs_time(S), ap.fig_pumping_vs_distance(S)):
        assert f is not None
    plt.close('all')
