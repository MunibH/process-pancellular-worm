"""Tests for notebooks/flow.py on synthetic fields with known motion (≈ 2–3 min; login-node safe).

    uv run --no-sync python tests/test_flow.py      (or python -m pytest tests/test_flow.py)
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

import flow as fl  # noqa: E402
from synthetic_flow import DT, PX_UM, build  # noqa: E402


def _run(S, truth, k, normalise=True, backward=True, sigma_t=0.0):
    sup = fl.support_mask(S)
    prep = fl.prep_frames(S, sup, truth['dt'], truth['frame_ok'], normalise=normalise, sigma_t=sigma_t)
    f = fl.flow_stack(prep['Sp'], prep['ok_frame'], k, backward=backward)
    ux, uy = fl.to_um_s(f['d'], k, truth['dt'])
    der = fl.derived(ux, uy, prep['Ss'], sup, truth['dt'], k)
    return sup, prep, f, ux, uy, der


def _blob_mask(truth, t, r=1.2):
    yy, xx = np.mgrid[0:66, 0:166]
    return ((yy - truth['y'][t]) / (6 * r)) ** 2 + ((xx - truth['x'][t]) / (12 * r)) ** 2 <= 1


def test_axis_and_units():
    S, truth = build('translate', T=40, v_px=2.0, direction=0.0, noise=0.02, bad_frac=0)   # +2 px along x per frame
    sup, prep, f, ux, uy, der = _run(S, truth, 1)
    t = 10
    m = _blob_mask(truth, t) & der['mask']
    d = f['d'][t]
    assert abs(np.nanmedian(d[1][m]) - 2.0) < 0.3, np.nanmedian(d[1][m])        # dx = +2
    assert abs(np.nanmedian(d[0][m])) < 0.3, np.nanmedian(d[0][m])              # dy ≈ 0
    assert abs(np.nanmedian(ux[t][m]) - 2.0 * PX_UM / DT) < 0.3 * PX_UM / DT
    # lag-4 alignment: pair (t, t+4) is attributed to volume t + 2
    A = fl.align(ux, 4)
    assert np.isnan(A[:2]).all() and np.array_equal(np.nan_to_num(A[2]), np.nan_to_num(ux[0]))
    assert fl.pair_ok(np.array([1, 1, 0, 1, 1, 1], bool), 2).tolist() == [False, False, False, True, False, False]


def test_translation_recovery_and_flat_speed_vs_lag():
    for v, lags, tol_k in ((0.5, (1, 2, 4), 1), (0.1, (2, 4), 4)):
        S, truth = build('translate', T=150, v_px=v, noise=0.12, seed=1)
        speeds = {}
        for k in lags:
            sup, prep, f, ux, uy, der = _run(S, truth, k)
            est, ang = [], []
            for t in range(5, 140, 7):
                if not f['ok'][t]:
                    continue
                m = _blob_mask(truth, t) & der['mask']
                ex, ey = np.nanmedian(ux[t][m]), np.nanmedian(uy[t][m])
                tx, ty = np.mean(truth['vx'][t:t + k]), np.mean(truth['vy'][t:t + k])
                est.append(np.hypot(ex, ey))
                tr = np.hypot(tx, ty) * PX_UM / DT
                ang.append(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(ey, ex) - np.arctan2(ty, tx)))))))
            speeds[k] = np.median(est)
            true = v * PX_UM / DT
            if k >= tol_k:
                assert abs(speeds[k] - true) / true < 0.25, (v, k, speeds[k], true)
                assert np.median(ang) < 15, (v, k, np.median(ang))
        if v == 0.5:
            vals = np.array([speeds[k] for k in lags])
            assert vals.max() / vals.min() < 1.25, speeds                           # flat across lags


def test_noise_speed_falls_as_one_over_k():
    S, truth = build('noise', T=120, noise=0.14, seed=2)
    sp, nc = {}, {}
    for k in (1, 2, 4):
        sup, prep, f, ux, uy, der = _run(S, truth, k, normalise=False, backward=False)   # pure noise: no pattern → raw units
        sp[k] = fl.speed_table(ux, uy, der['mask'])['q50']
        nc[k] = fl.noise_control(prep['Sp'], prep['ok_frame'], sup, k, truth['dt'], n_frames=20, n_rep=1)['q50']
    ks = np.log(np.array([1, 2, 4.]))
    slope = np.polyfit(ks, np.log([sp[1], sp[2], sp[4]]), 1)[0]
    assert -1.3 < slope < -0.7, (slope, sp)
    # on pure noise the shared frame of the control pair anchors the solver, so the control is low by up to ~2x;
    # on data with a pattern (the real case) the shared part is the pattern itself and this bias vanishes
    for k in (1, 2, 4):
        assert 0.4 < nc[k] / sp[k] < 1.5, (k, nc[k], sp[k])


def test_separable_rise_needs_normalisation():
    """A brightening fixed pattern must not move; without normalisation the solver reads it as expansion."""
    S, truth = build('separable_rise', T=80, noise=0.08, seed=3, bad_frac=0, rise_tau_s=8.0)
    yy, xx = np.mgrid[0:66, 0:166]
    core = ((yy - 33) / 5) ** 2 + ((xx - 79.5) / 10) ** 2 <= 1
    out = {}
    for norm in (True, False):
        sup, prep, f, ux, uy, der = _run(S, truth, 2, normalise=norm, backward=False)
        early = f['ok'] & (np.arange(80) < 30)
        out[norm] = dict(q50=fl.speed_table(ux, uy, der['mask'])['q50'],
                         div_core=float(np.nanmean(der['div'][early][:, core & der['mask']])),
                         noise=fl.noise_control(prep['Sp'], prep['ok_frame'], sup, 2, truth['dt'], n_frames=20, n_rep=1)['q50'])
    assert out[True]['q50'] < 1.5 * out[True]['noise'], out                     # normalised: no motion beyond noise
    assert out[False]['div_core'] > 0.05, out                                   # raw: brightening → apparent expansion
    assert abs(out[True]['div_core']) < 0.2 * out[False]['div_core'], out       # normalised: removed


def test_widen_gives_positive_divergence():
    S, truth = build('widen', T=150, noise=0.05, seed=4)
    sup, prep, f, ux, uy, der = _run(S, truth, 4, normalise=False)
    yy, xx = np.mgrid[0:66, 0:166]
    core = ((yy - 33) / 5) ** 2 + ((xx - 99.5) / 10) ** 2 <= 1
    sel = f['ok']
    dv = np.nanmean(der['div'][sel][:, core & der['mask']])
    # theory for a blob with σ(t) ∝ (1 + a t): u = (σ'/σ) r → div = 2 σ'/σ (per s) in 2-D
    s = truth['sigma_x']
    th = np.mean(2 * np.gradient(s, DT) / s)
    assert dv > 0, dv
    assert abs(dv - th) / th < 0.5, (dv, th)
    m = _blob_mask(dict(x=np.full(150, 99.5), y=np.full(150, 33)), 0) & der['mask']
    assert abs(np.nanmedian(ux[sel][:, m])) < 0.2 * PX_UM / DT                 # no net translation


def test_translate_rise_normalised_recovers_motion():
    S, truth = build('translate_rise', T=160, v_px=0.5, direction=0.0, noise=0.1, seed=5)
    res = {}
    for norm in (True, False):
        sup, prep, f, ux, uy, der = _run(S, truth, 2, normalise=norm)
        est, dv = [], []
        for t in range(5, 150, 6):
            if f['ok'][t]:
                m = _blob_mask(truth, t) & der['mask']
                est.append(np.nanmedian(ux[t][m]))
                dv.append(np.nanmean(der['div'][t][m]))
        res[norm] = (np.median(est), np.mean(dv))
    true = 0.5 * PX_UM / DT
    assert abs(res[True][0] - true) / true < 0.30, res                         # TV-L1 under-estimates smooth blobs by ~15–25 %
    assert abs(res[True][1]) < abs(res[False][1]), res                          # raw divergence is biased upward


def test_nan_handling_and_reliability():
    S, truth = build('translate', T=80, v_px=0.5, noise=0.1, seed=6, bad_frac=0.1)
    sup, prep, f, ux, uy, der = _run(S, truth, 2)
    bad = np.flatnonzero(~truth['frame_ok'])
    for b in bad:
        for t in range(max(0, b - 2), min(80, b + 1)):
            assert not f['ok'][t] and np.isnan(f['d'][t]).all()
    assert np.isnan(der['speed'][:, ~der['mask']]).all()
    ok = np.flatnonzero(f['ok'])
    assert np.isfinite(der['speed'][ok][:, der['mask']]).all()
    rel = fl.reliable(f['fb_err'], f['d'])
    t = ok[5]
    assert rel[t][_blob_mask(truth, t) & der['mask']].mean() > 0.9
    Sn, tn = build('noise', T=30, noise=0.14, seed=7)
    sup, prep, f, ux, uy, der = _run(Sn, tn, 2, normalise=False)
    assert np.nanmean(rel[t][der['mask']]) >= 0                                  # defined
    frac = np.nanmean(fl.reliable(f['fb_err'], f['d'])[f['ok']][:, der['mask']])
    assert frac < 0.5, frac


def test_eta_detects_event_and_tracers_follow_motion():
    S, truth = build('events', T=400, v_px=0.6, noise=0.08, seed=8, bad_frac=0)
    sup, prep, f, ux, uy, der = _run(S, truth, 2)
    k = 2
    m = der['mask']
    yy, xx = np.mgrid[0:66, 0:166]
    core = (((yy - truth['y'][0]) / 8) ** 2 + ((xx - truth['x'][0]) / 16) ** 2 <= 1) & m   # blob region (it oscillates about the centre)
    fields = {'u_x': fl.align(np.where(m[None], ux, np.nan), k), 'speed': fl.align(der['speed'], k)}
    rel = None
    r = fl.eta_fields(fields, truth['onsets_ant'], truth['dt'], core, n_shift=100, keep_maps=False)
    rel = r['rel']
    resp = (rel >= 2) & (rel <= 7)
    tr = r['fields']['u_x']
    assert np.nanmean(tr['trace'][resp]) < np.nanmean(tr['null_trace_lo'][resp]), (np.nanmean(tr['trace'][resp]), tr['null_trace_lo'][resp])
    # speed inside a flat blob top is regularisation noise even when still, so only ask for a rise above the null median
    sp = fl.eta_fields(fields, truth['onsets'], truth['dt'], core, n_shift=100, keep_maps=False)['fields']['speed']
    assert np.nanmean(sp['trace'][resp]) > np.nanmedian(sp['null_trace'][:, resp]), (np.nanmean(sp['trace'][resp]), np.nanmedian(sp['null_trace'][:, resp]))
    rng = np.random.default_rng(3)
    sh = fl.eta_fields(fields, rng.integers(20, 380, truth['onsets_ant'].size), truth['dt'], core, n_shift=100, keep_maps=False)
    s = sh['fields']['u_x']
    assert np.nanmean(s['trace'][resp]) > np.nanmean(s['null_trace_lo'][resp]) - 0.05
    # tracers through the first (anterior-ward) motion window
    on = int(truth['onsets'][0])
    span = int(8 / DT)
    seeds = np.array([[truth['y'][on], truth['x'][on]]], np.float32)
    uxa, uya = fields['u_x'], fl.align(np.where(m[None], uy, np.nan), k)
    p = fl.tracers(np.nan_to_num(uxa), np.nan_to_num(uya), seeds, on, on + span, truth['dt'])
    disp = p[0, -1, 1] - p[0, 0, 1]
    true = truth['x'][on + span] - truth['x'][on]
    assert abs(disp - true) / abs(true) < 0.3, (disp, true)
    null = fl.tracer_null(np.nan_to_num(uxa), np.nan_to_num(uya), seeds, on, on + span, truth['dt'], n=10)
    assert abs(np.median(null[:, 0, 1])) < abs(true) * 0.5


def test_float16_round_trip():
    S, truth = build('translate', T=40, v_px=0.5, noise=0.1, seed=9)
    sup, prep, f, ux, uy, der = _run(S, truth, 2, backward=False)
    d16 = f['d'].astype(np.float16).astype(np.float32)
    ux2, uy2 = fl.to_um_s(d16, 2, truth['dt'])
    der2 = fl.derived(ux2, uy2, prep['Ss'], sup, truth['dt'], 2)
    ok = f['ok']
    a, b = fl.speed_table(ux, uy, der['mask'])['q50'], fl.speed_table(ux2, uy2, der2['mask'])['q50']
    assert abs(a - b) / a < 0.02, (a, b)
    c, d = np.nanmean(np.abs(der['div'][ok][:, der['mask']])), np.nanmean(np.abs(der2['div'][ok][:, der2['mask']]))
    assert abs(c - d) / c < 0.05, (c, d)


def test_integration_raises_snr_and_coherence_separates_motion_from_noise():
    """Frame integration (W = k/2) with a long lag: a slow blob is recovered within 25 % at k = 8 / W = 4 even when a
    1-s lag is noise-dominated; the 10-s window-mean coherence is high on the moving blob and low for pure noise,
    and the noise-sequence null reproduces the noise coherence."""
    S, truth = build('translate', T=260, v_px=0.2, direction=0.0, noise=0.2, seed=11, bad_frac=0)
    sup = fl.support_mask(S)
    prep = fl.prep_frames(S, sup, truth['dt'], truth['frame_ok'])
    true = 0.2 * PX_UM / DT
    est, coh_blob = {}, {}
    for k, w in ((2, 1), (8, 4)):
        f = fl.flow_stack(prep['Sp'], prep['ok_frame'], k, backward=True, w=w)
        ux, uy = fl.to_um_s(f['d'], k, truth['dt'])
        rel = fl.reliable(f['fb_err'], f['d'])
        m = fl.erode(sup)
        ux_a = fl.align(np.where(rel & m[None], ux, np.nan), k)
        uy_a = fl.align(np.where(rel & m[None], uy, np.nan), k)
        wm = fl.window_mean_flow(ux_a, uy_a, truth['dt'], 10.0, m)
        vals, cs = [], []
        for t in range(20, 240, 10):
            b = _blob_mask(truth, t) & m
            vals.append(np.nanmedian(wm['u_x'][t][b]))
            cs.append(np.nanmedian(wm['coh'][t][b]))
        est[k], coh_blob[k] = np.median(vals), np.median(cs)
    assert abs(est[8] - true) / true < 0.25, (est, true)
    assert coh_blob[8] > 0.8, coh_blob
    assert abs(est[8] - true) <= abs(est[2] - true) + 0.05, (est, true)        # integration does not hurt
    # pure noise: low coherence, and the synthetic noise sequence reproduces it
    Sn, tn = build('noise', T=200, noise=0.14, seed=12, bad_frac=0)
    supn = fl.support_mask(Sn)
    pn = fl.prep_frames(Sn, supn, tn['dt'], tn['frame_ok'], normalise=False)
    f = fl.flow_stack(pn['Sp'], pn['ok_frame'], 8, backward=False, w=4)
    ux, uy = fl.to_um_s(f['d'], 8, tn['dt'])
    mn = fl.erode(supn)
    wm = fl.window_mean_flow(fl.align(np.where(mn[None], ux, np.nan), 8), fl.align(np.where(mn[None], uy, np.nan), 8), tn['dt'], 10.0, mn)
    c = wm['coh'][:, mn]
    frac = float(np.nanmean(c >= fl.COH_MIN))
    seq = fl.noise_sequence(pn['Sp'], pn['ok_frame'], supn, 8, tn['dt'], w=4, n_frames=80, n_base=1, window_s=10.0)
    assert np.nanmedian(c) < 0.6 and frac < 0.6, (np.nanmedian(c), frac)
    assert coh_blob[8] > np.nanmedian(c) + 0.25, (coh_blob, np.nanmedian(c))
    assert abs(seq['coh_frac'] - frac) < 0.3, (seq['coh_frac'], frac)
    assert 0.0 <= seq['rho'] < 0.5, seq['rho']                                     # white synthetic noise


def test_front_velocity_measures_spreading():
    """v_n (outward-positive normal velocity of the iso-contours): a widening blob → positive, within 30 % of the
    contour speed; a separable rise → positive on the raw signal and ≈ 0 after normalisation; a translating blob →
    v·n̂ (positive on the leading edge, negative on the trailing edge)."""
    # widen: contour at distance r from the centre moves at r·σ'/σ
    S, truth = build('widen', T=150, noise=0.03, seed=13, bad_frac=0)
    sup = fl.support_mask(S)
    prep = fl.prep_frames(S, sup, DT, truth['frame_ok'], normalise=False)
    fr = fl.front_velocity(prep['Sp'], sup, DT, prep['ok_frame'], sigma_t_s=2.0)
    yy, xx = np.mgrid[0:66, 0:166]
    s = truth['sigma_x']
    t = 75
    ring = (np.abs(np.hypot((yy - 33) / (6 * s[t] / 12), (xx - 99.5) / s[t]) - 1.0) < 0.15) & fr['mask']
    v = fr['v_n'][t][ring]
    v = v[np.isfinite(v)]
    assert v.size > 20 and np.median(v) > 0, (v.size, np.median(v) if v.size else None)
    # contour speed along x at the ring (r = σ): dσ/dt in px/frame → µm/s (y is scaled by 0.5, average radius ≈ 0.75 σ)
    rate = np.gradient(s, DT)[t] * PX_UM
    assert abs(np.median(v) - 0.75 * rate) / (0.75 * rate) < 0.35, (np.median(v), rate)
    # separable rise: raw spreads, normalised does not
    S, truth = build('separable_rise', T=80, noise=0.05, seed=14, bad_frac=0, rise_tau_s=8.0)
    sup = fl.support_mask(S)
    out = {}
    for norm in (False, True):
        prep = fl.prep_frames(S, sup, DT, truth['frame_ok'], normalise=norm)
        fr = fl.front_velocity(prep['Sp'], sup, DT, prep['ok_frame'], sigma_t_s=2.0)
        early = slice(5, 25)
        out[norm] = float(np.nanmean(fr['v_n'][early]))
    assert out[False] > 0.1, out
    assert abs(out[True]) < 0.3 * out[False], out
    # translation: v_n = v·n̂ → + on the leading (posterior) edge, − on the trailing edge, |v_n| ≈ v there
    S, truth = build('translate', T=60, v_px=0.6, direction=0.0, noise=0.03, seed=15, bad_frac=0)
    sup = fl.support_mask(S)
    prep = fl.prep_frames(S, sup, DT, truth['frame_ok'], normalise=False)
    fr = fl.front_velocity(prep['Sp'], sup, DT, prep['ok_frame'], sigma_t_s=1.0)
    t = 30
    lead = (np.abs(xx - (truth['x'][t] + 12)) < 2) & (np.abs(yy - truth['y'][t]) < 3) & fr['mask']
    trail = (np.abs(xx - (truth['x'][t] - 12)) < 2) & (np.abs(yy - truth['y'][t]) < 3) & fr['mask']
    vl, vt = np.nanmedian(fr['v_n'][t][lead]), np.nanmedian(fr['v_n'][t][trail])
    true = 0.6 * PX_UM / DT
    assert vl > 0 and vt < 0, (vl, vt)
    assert abs(vl - true) / true < 0.3 and abs(-vt - true) / true < 0.3, (vl, vt, true)
    assert np.nanmedian(fr['fx'][t][lead]) > 0 and np.nanmedian(fr['fx'][t][trail]) > 0   # vector points +x on both edges


if __name__ == '__main__':
    import time
    only = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn) and (not only or any(o in name for o in only)):
            t0 = time.time()
            fn()
            print(f'{name}: ok ({time.time() - t0:.0f}s)')
