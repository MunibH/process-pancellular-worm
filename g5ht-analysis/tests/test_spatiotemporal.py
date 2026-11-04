"""Tests for notebooks/spatiotemporal.py on synthetic kymographs with known structure (≈ 1 min; login-node safe).

    uv run --no-sync python tests/test_spatiotemporal.py      (or python -m pytest tests/test_spatiotemporal.py)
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

import spatiotemporal as st  # noqa: E402
from synthetic_spatiotemporal import COARSE_UM, build  # noqa: E402


def test_separability_detects_front():
    P0, _ = build(front=False, noise=0.05)
    P1, _ = build(front=True, noise=0.05)
    s0, s1 = st.separability(P0['K_fluc'])['share1'], st.separability(P1['K_fluc'])['share1']
    assert s0 > 0.8, s0                       # one mode + noise
    assert s1 < s0 - 0.1, (s0, s1)            # the travelling front needs more components


def test_front_position_and_speed():
    P, truth = build()
    F = st.spatial_features(P, thetas=(2.0,))
    xf, cens = F['xf_2'].to_numpy(), F['cens_2'].to_numpy(bool)
    ok = np.isfinite(xf) & ~cens & np.isfinite(truth['xf'])
    assert ok.mean() > 0.5, ok.mean()
    off = np.nanmedian(xf[ok] - truth['xf'][ok])            # the posterior edge of the bump sits a constant bit behind its centre
    err = np.nanmedian(np.abs(xf[ok] - truth['xf'][ok] - off))
    assert err <= COARSE_UM, err              # within one coarse bin
    vf = np.abs(F['vf_2'].to_numpy())
    mid = ok & (truth['xf'] > 20) & (truth['xf'] < 120)      # away from the turning points the speed is constant
    v = np.nanmedian(vf[mid])
    assert abs(v - truth['front_speed']) / truth['front_speed'] < 0.25, (v, truth['front_speed'])


def test_centre_of_mass_tracks_front():
    P, truth = build()
    F = st.spatial_features(P, thetas=(2.0,))
    ok = np.isfinite(F['x_cm']) & np.isfinite(truth['xf'])
    r = np.corrcoef(F['x_cm'][ok], truth['xf'][ok])[0, 1]
    assert r > 0.8, r
    assert F['defined'].mean() > 0.9


def test_gating_detected_and_survives_stratification():
    P, truth = build(T=2400, gated=True, p_rev_gate=0.2, front_width=10.0, seed=1)
    F = st.spatial_features(P, thetas=(2.0,))
    g = st.gating_map(P, F, thetas=(2.0,), vars=('is_reverse',), n_perm=60)
    E, Es = g['effect']['is_reverse'][0], g['effect_strat']['is_reverse'][0]
    x = g['x']
    post = (x >= truth['x_star']) & (x <= truth['x_star'] + 35)   # the bump there means the front is past x_star
    ant = x < truth['x_star'] - 35
    assert np.nanmax(E[post]) > g['fwer']['is_reverse'], (np.nanmax(E[post]), g['fwer']['is_reverse'])
    assert np.nanmax(Es[post]) > g['fwer_strat']['is_reverse'], (np.nanmax(Es[post]), g['fwer_strat']['is_reverse'])
    assert np.nanmax(E[post]) > np.nanmean(E[ant]) + 0.05


def test_no_gating_without_gate():
    P, _ = build(gated=False, seed=2)
    F = st.spatial_features(P, thetas=(2.0,))
    g = st.gating_map(P, F, thetas=(2.0,), vars=('is_reverse',), n_perm=60)
    Es = g['effect_strat']['is_reverse'][0]
    assert np.nanmax(np.abs(Es)) < g['fwer_strat']['is_reverse'] * 1.1, (np.nanmax(np.abs(Es)), g['fwer_strat']['is_reverse'])


def test_nested_decoding_space_vs_noise_control():
    P, truth = build(gated=True, seed=3)
    F = st.spatial_features(P, thetas=(2.0,))
    sep = st.separability(P['K_fluc'])
    sets = st.feature_sets(P, F, sep, theta=2.0)
    for k in ('mean', 'mean+resid', 'mean+resid_null'):
        assert sets[k].shape[0] == len(F), k
    assert sets['mean+resid'].shape[1] == sets['mean+resid_null'].shape[1]
    y = P['T']['vel_lp'].to_numpy()
    def cv_r2(X):
        cv = st.sm._blocked_cv(np.nan_to_num(X), y, P['dt'])
        return st.sm._score(cv, y)[0]
    r_mean, r_sp, r_null = cv_r2(sets['mean']), cv_r2(sets['mean+resid']), cv_r2(sets['mean+resid_null'])
    assert r_sp > r_null + 0.02, (r_mean, r_sp, r_null)          # the front carries behaviour information


def test_scale_sensitivity():
    P, _ = build(seed=4)
    P10 = dict(P, K_abs=P['K_abs'] * 10, K_fluc=P['K_fluc'] * 10, Ks_abs=P['Ks_abs'] * 10, Ks_fluc=P['Ks_fluc'] * 10,
               noise=P['noise'] * 10)
    g1, g10 = st.gain_map(P, 'vel_lp', n_shift=5), st.gain_map(P10, 'vel_lp', n_shift=5)
    assert np.allclose(g10['G'], 10 * g1['G'], equal_nan=True, rtol=1e-6)
    assert np.allclose(g10['r'], g1['r'], equal_nan=True, atol=1e-9)
    e1, e10 = st.eta_kymo(P, 'reverse', n_shift=5), st.eta_kymo(P10, 'reverse', n_shift=5)
    assert np.allclose(e10['A'], 10 * e1['A'], equal_nan=True, rtol=1e-6)
    F1, F10 = st.spatial_features(P, thetas=(1.0,)), st.spatial_features(P10, thetas=(10.0,))
    assert np.allclose(F10['m0'], 10 * F1['m0'], equal_nan=True, rtol=1e-6)
    assert np.allclose(F10['rho'], F1['rho'], equal_nan=True, atol=1e-6)        # scale-free
    assert np.allclose(F10['xf_10'], F1['xf_1'], equal_nan=True)                # threshold scaled with the signal
    r1 = st.encode_bin(P, 5, 'leaky', 'vel_lp', n_shift=3)
    r10 = st.encode_bin(P10, 5, 'leaky', 'vel_lp', n_shift=3)
    assert abs(r10['sd_beh'] - 10 * r1['sd_beh']) < 1e-6 * max(1, abs(r1['sd_beh'])), (r1['sd_beh'], r10['sd_beh'])
    assert abs(r10['gain'] - 10 * r1['gain']) < 1e-6 * max(1, abs(r1['gain']))
    assert r10['tau'] == r1['tau']


def test_save_load_roundtrip():
    import tempfile
    import pandas as pd
    P, _ = build(T=300, seed=5)
    F = st.spatial_features(P, thetas=(1.0,))
    d = dict(name='syn', dt=P['dt'], x=P['x'], F=F, gain={'vel_lp': dict(G=np.ones((3, 4)), fwer_G=0.5)}, nothing=None)
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, 'features_syn.npz')
        st.save_npz(d, f)
        z = st.load_npz(f)
    assert z['name'] == 'syn' and abs(z['dt'] - P['dt']) < 1e-12
    assert isinstance(z['F'], pd.DataFrame) and z['F'].shape == F.shape
    assert z['gain']['vel_lp']['G'].shape == (3, 4) and z['gain']['vel_lp']['fwer_G'] == 0.5 and z['nothing'] is None


def test_paired_rows_across_feature_sets():
    """Every decoding set is scored on the same frames, and short gaps in the kymograph do not remove rows."""
    P, _ = build(T=600, seed=6)
    for a, b in ((104, 107), (109, 112), (300, 314)):      # two short gaps (filled) and one 7 s gap (kept) in the raw kymograph
        for key in ('K_abs', 'K_fluc'):
            P[key][a:b] = np.nan
    F = st.spatial_features(P, thetas=(1.0,))
    sep = st.separability(P['K_fluc'])
    XY = st.decode_inputs({'syn': P}, {'syn': F}, {'syn': sep})
    d = XY['syn']
    masks = [np.isfinite(d[k]).all(1) for k in st.FEATURE_SETS]
    for m in masks[1:]:
        assert np.array_equal(m, masks[0])
    assert masks[0].sum() > 0.35 * len(F), masks[0].sum()   # short gaps filled; the lag window and the long gap cost ~90 s each
    assert masks[0].sum() == np.isfinite(d['mean+resid']).all(1).sum()   # the shifted null set costs no extra rows
    assert np.array_equal(d['rows_ok'], masks[0])


def test_load_rfp_zmip_cache():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        np.savez_compressed(os.path.join(td, 'rfp_zmip_fake.npz'), zmip=np.ones((66, 166), np.float32),
                            n_valid_col=np.full(166, 7), n_valid_dv=np.full(66, 7), x_native=st.ap_um(np.arange(166)),
                            dv_um=np.arange(66) * st.BIN_UM)
        rz = st.load_rfp_zmip('fake', cache_dir=td)
    assert rz['zmip'].shape == (66, 166) and abs(rz['x_native'][33] + 0.3 * st.BIN_UM) < 1e-6


def test_explainer_figures_run():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    P, _ = build(T=400, seed=7)
    F = st.spatial_features(P, thetas=(1.0, 2.0))
    sep = st.separability(P['K_fluc'])
    assert isinstance(st.fig_residual_explainer(P, sep, F), Figure)
    assert isinstance(st.fig_residual_synthetic(T=300), Figure)
    rz = dict(zmip=np.random.default_rng(0).random((66, 166)).astype(np.float32), n_valid_col=np.full(166, 7),
              n_valid_dv=np.full(66, 7), x_native=st.ap_um(np.arange(166)), dv_um=np.arange(66) * st.BIN_UM)
    P['support'] = np.ones(166, bool)
    P['common'] = np.ones(166, bool)
    P['starts'] = np.arange(0, 166, st.COARSE)
    assert isinstance(st.fig_setup_anatomy(P, F, rz, theta=1.0), Figure)


def test_level_vs_kymo_sets_and_synthetic_gain():
    """The kymo and level designs have the same size and rows; with a behaviour that depends on the front position
    the full kymograph decodes it better than its level-only part."""
    P, truth = build(gated=True, seed=9)
    F = st.spatial_features(P, thetas=(1.0,))
    sep = st.separability(P['K_fluc'])
    XY = st.decode_inputs({'syn': P}, {'syn': F}, {'syn': sep}, sets=st.LEVEL_SETS, builder=st.feature_sets_level)
    d = XY['syn']
    assert d['kymo'].shape == d['level'].shape
    assert np.array_equal(np.isfinite(d['kymo']).all(1), np.isfinite(d['level']).all(1))
    rec = st.level_recon(P, sep)
    ok = np.isfinite(rec) & np.isfinite(P['K_fluc']) & np.isfinite(sep['R'])
    assert np.allclose((rec + sep['R'])[ok], (P['K_fluc'] - np.nanmean(P['K_fluc'], 0, keepdims=True))[ok], atol=1e-9)
    y = P['T']['is_reverse'].to_numpy()
    def cv_r2(X):
        cv = st.sm._blocked_cv(np.nan_to_num(X), y, P['dt'])
        return st.sm._score(cv, y)[0]
    r_k, r_l = cv_r2(d['kymo']), cv_r2(d['level'])
    assert r_k > r_l + 0.05, (r_k, r_l)                     # the gate sits on the front position, invisible to the level
    tab, kern = st.encode_bins(P, models=('leaky',), vars=('vel_lp',), n_shift=3, signal='level')
    assert (tab.signal == 'level').all() and len(tab) == len(P['x']) and 'leaky|vel_lp' in kern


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
