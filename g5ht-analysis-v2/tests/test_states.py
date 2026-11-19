"""states: bending angles / events, the HMM wrapper, volume occupancy and the triggered kymograph, on synthetic data
with known answers."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from g5ht_analysis.states import bends as BD, features as FT, model as MD
from g5ht_analysis.states.config import Config

FS = 20.0


def _polyline(angles_deg, seg=10.0, n_per=10):
    """Centreline (row, col) px starting at the nose: straight pieces turning by angles_deg at each joint."""
    pts, p, h = [np.zeros(2)], np.zeros(2), 0.0
    for a in [0.0] + list(angles_deg):
        h += np.radians(a)
        for _ in range(n_per):
            p = p + seg / n_per * np.array([np.sin(h), np.cos(h)])
            pts.append(p)
    return np.array(pts)


def test_angle_is_zero_when_straight_and_signed():
    a = BD.angle(np.array([0.0, 2.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert abs(a) < 1e-9
    left = BD.angle(np.array([1.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    right = BD.angle(np.array([-1.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.isclose(abs(left), 90) and np.isclose(left, -right)
    # same magnitude as swt bending.ipynb: 180 - interior angle between vertex->front and vertex->back
    u, v = np.array([1.0, 0.0]), np.array([0.0, -1.0])
    interior = np.degrees(np.arccos(u @ v))
    assert np.isclose(abs(left), 180 - interior)


def test_points_at_fixed_micrometres():
    spl = np.stack([np.zeros(101), np.arange(101.0)], 1)[None]          # 100 px long, straight along the columns
    L = np.array([800.0])                                               # ... which is 800 µm
    p = BD.points_at(spl, L, [0.0, 40.0, 400.0, 900.0])
    assert np.allclose(p[0, :3, 1], [0, 5, 50])
    assert np.isnan(p[0, 3]).all()                                      # beyond the visible length


def test_bending_events_follow_the_two_criteria():
    t = np.arange(0, 20, 1 / FS)
    b = 20 * np.sin(2 * np.pi * 0.5 * t)                                # crosses the midline: criterion 1
    ev = BD.events(b, t, prom=2.0, alpha=0.5)
    assert len(ev) > 10 and (ev.crit == 1).all()
    assert np.allclose(ev.amp, 40, atol=1) and np.allclose(ev.dur_s, 2.0, atol=0.1)
    f = BD.frequency(ev, np.ones(t.size, bool), FS, 5.0)
    assert np.allclose(f[150:250], 0.5, atol=0.11)                      # events/s / 2 = 0.5 Hz
    b2 = 30 + 10 * np.sin(2 * np.pi * 0.5 * t)                          # same side, swing 20 > 0.5 * 20..40 at minima
    ev2 = BD.events(b2, t, prom=2.0, alpha=0.5)
    assert (ev2.crit == 2).all()
    starts_low = ev2[ev2.sp < 30]                                       # SP = 20: |20 - 40| = 20 > 10 -> event
    starts_high = ev2[ev2.sp > 30]                                      # SP = 40: |40 - 20| = 20 = 0.5 * 40 -> not > : none
    assert len(starts_low) > 3 and len(starts_high) == 0
    b3 = 30 + 2 * np.sin(2 * np.pi * 0.5 * t)                           # swing 4 < 0.5 * 28: fails both
    assert len(BD.events(b3, t, prom=1.0, alpha=0.5)) == 0
    b[100:104] = np.nan                                                 # an invalid frame inside: no event across it
    ev4 = BD.events(b, t, prom=2.0)
    assert not ((ev4.i_sp < 100) & (ev4.i_ep > 104)).any()


def test_deep_bends_threshold_and_duration():
    t = np.arange(0, 10, 1 / FS)
    b = np.zeros(t.size)
    b[20:25] = 120                                                      # 0.25 s: too short
    b[100:140] = -110                                                   # 2 s
    D = BD.deep_bends(b, t, FS, 90.0, 0.5)
    assert len(D) == 1 and D.i0[0] == 100 and np.isclose(D.dur_s[0], 2.0)


def test_nose_angle_from_a_bent_centreline():
    spl = _polyline([30.0], seg=50.0, n_per=50)                         # 100 px, one 30 deg turn half way
    kin = SimpleNamespace(splines=np.repeat(spl[None], 3, 0), length_um=np.full(3, 100.0), kp=None, t=np.arange(3.0))
    cfg = Config().with_(bend=dict(nose_um=(50.0, 90.0), head_um=(50.0, 95.0), body_um=(50.0, 98.0)))
    raw = BD.raw_angles(kin, cfg)
    assert np.allclose(np.abs(raw['b_nose']), 30, atol=0.5)
    assert np.allclose(np.abs(raw['b_body']), 30, atol=0.5)


def _two_state(n=6000, seed=0, d=3):
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.03, 0.97]])
    s = np.zeros(n, int)
    for i in range(1, n):
        s[i] = rng.choice(2, p=A[s[i - 1]])
    mu = np.array([[-1.0] * d, [1.5] * d])
    return s, mu[s] + rng.normal(0, 1.0, (n, d)), A


def test_hmm_recovers_planted_states_and_beats_wrong_k_on_held_out():
    cfg = Config().with_(model=dict(n_iter=40, sticky=0.0, step=1))
    s, X, A = _two_state()
    h = MD.fit_hmm(X[:4000], [4000], 2, cfg.model, seed=0)
    pred = h.predict(X[4000:])
    assert MD.ari(pred, s[4000:]) > 0.85
    o = np.argsort(h.means_[:, 0])
    assert np.allclose(h.transmat_[np.ix_(o, o)], A, atol=0.03)
    ll = {k: MD.score(MD.fit_hmm(X[:4000], [4000], k, cfg.model), X[4000:], [2000]) for k in (1, 2, 4)}
    assert ll[2] > ll[1] + 0.2 and ll[4] < ll[2] + 0.02              # 1 state is clearly worse, 4 no better
    curve = pd.DataFrame(dict(k=[1, 2, 3, 4], heldout=[ll[1], ll[2], ll[2] + 0.001, ll[4]]))
    assert MD.choose_k(curve, cfg.model) == 2
    assert MD.choose_k(curve, cfg.model, fixed=5) == 5
    p = MD.params(h)
    assert np.array_equal(MD.from_params(p).predict(X[4000:]), pred)


def test_sequences_split_at_long_gaps_and_bridge_short_ones():
    ok = np.ones(400, bool)
    ok[100:103] = False                                                 # 0.15 s: bridged
    ok[200:260] = False                                                 # 3 s: split
    ok[390:] = False
    seqs = FT.sequences(ok, FS, 0.25, 2.0)
    assert seqs == [(0, 200), (260, 390)]
    Z = np.arange(400.0)[:, None] * np.ones((1, 2))
    Z[~ok] = np.nan
    Zf = FT.fill(Z, seqs)
    assert np.allclose(Zf[100:103, 0], [100, 101, 102]) and np.isnan(Zf[220, 0])
    X, lengths, index = MD.stack({'w': Z}, Config().feat)
    assert lengths == [200, 130] and len(X) == 330 and np.isfinite(X).all()


def test_bouts_onsets_and_volume_occupancy():
    s = np.r_[np.zeros(40), np.ones(60), np.zeros(10), np.ones(5), -np.ones(5), np.zeros(80)].astype(int)
    t = np.arange(s.size) / FS
    b = MD.bouts(s, t)
    assert list(b.state) == [0, 1, 0, 1, 0] and np.isclose(b.dur_s[1], 3.0) and b.prev[1] == 0
    mc = Config().model
    on = MD.onsets(s, t, 1, mc)
    assert np.allclose(on, [2.0])                                       # the 0.25 s bout is too short to count
    post = np.eye(2)[np.clip(s, 0, 1)].astype(float)
    vol = np.arange(s.size) // 10
    occ, maj = MD.to_volumes(post, s, vol, s.size // 10)
    assert np.allclose(np.nansum(occ, 1)[np.isfinite(occ).all(1)], 1.0)
    assert maj[0] == 0 and maj[5] == 1 and occ[11, 1] == 1.0
    C = MD.transitions(s, 2)
    assert C[0, 1] == 2 and C[1, 0] == 1                                 # the switch into the unclassified gap is not counted


def test_standardise_keeps_zero_for_signed_features():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(dict(vel=rng.normal(5, 2, 2000), speed=np.abs(rng.normal(5, 2, 2000))))
    Z, info = FT.standardise(X)
    assert info['vel'][0] == 'signed' and info['vel'][1] == 0.0
    assert np.sign(Z['vel']).equals(np.sign(X['vel']))
    assert abs(np.median(Z['speed'])) < 1e-9


def test_triggered_kymograph_recovers_a_planted_delay():
    from g5ht_analysis.states import spatial as SP
    rng = np.random.default_rng(0)
    T, B, dt = 1500, 12, 0.5
    onsets = np.arange(100, 1400, 90)
    K = rng.normal(0, 0.3, (T, B))
    delay = np.arange(B)                                                # posterior positions respond later
    for o in onsets:
        for b in range(B):
            K[o + delay[b]:o + delay[b] + 20, b] += 2.0
    cfg = Config().with_(evoke=dict(n_null=60, trig_pre_s=10.0, trig_post_s=20.0, baseline_s=4.0))
    d = SimpleNamespace(cfg=cfg, dt=dt, extra={'kymo_z': dict(K=K, x=np.arange(B) * 10.0)})
    tk = SP.triggered_kymo(d, onsets)
    assert tk['n'] == len(onsets) and tk['mean'].shape == (B, 61)
    lag = SP.onset_lag(tk, 0.5)
    assert np.allclose(lag, delay * dt, atol=dt)
    null = SP.triggered_kymo(d, rng.integers(50, 1400, len(onsets)), seed=1)
    assert np.nanmax(np.abs(null['mean'])) < np.nanmax(np.abs(tk['mean'])) / 2
