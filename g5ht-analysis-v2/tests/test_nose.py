"""nose: the nose bending angle, its QC and its frequency on synthetic centrelines with known answers."""
from types import SimpleNamespace

import numpy as np
import pytest

from g5ht_analysis.nose import figures as F, metrics as NM
from g5ht_analysis.nose.config import Config

FS = 20.0
UM = NM.UM_PER_PX


def worm(beta_deg: float, L_um: float = 500.0, phi0_deg: float = 20.0, vertex_um: float = 40.0,
         centre=(366.0, 484.0), n: int = 101) -> np.ndarray:
    """(n, 2) centreline (row, col) px, index 0 = nose: straight body heading phi0 (counter-clockwise on screen),
    (L_um / 100 must divide vertex_um and 80 µm so the corner sits on a node: interpolation would cut it)
    nose segment (the first vertex_um) turned by beta (+ = counter-clockwise on screen)."""
    s = np.linspace(0, L_um, n)
    e0 = np.array([np.cos(np.radians(phi0_deg)), np.sin(np.radians(phi0_deg))])
    ef = np.array([np.cos(np.radians(phi0_deg + beta_deg)), np.sin(np.radians(phi0_deg + beta_deg))])
    xy = np.where(s[:, None] <= vertex_um, (vertex_um - s)[:, None] * ef, -(s - vertex_um)[:, None] * e0)  # y up
    return np.column_stack([centre[0] - xy[:, 1] / UM, centre[1] + xy[:, 0] / UM])


def fake_kin(betas, L_um=500.0, kp=None, **kw):
    spl = np.stack([worm(b, L_um, **kw) for b in betas])
    N = len(betas)
    return SimpleNamespace(name='syn', fs=FS, t=np.arange(N) / FS, splines=spl, length_um=np.full(N, L_um),
                           kp=kp, valid=np.ones(N, bool))


@pytest.mark.parametrize('fit', ['chord', 'line'])
def test_angle_sign_and_magnitude(fit):
    betas = np.array([-60.0, -20.0, 0.0, 25.0, 70.0])
    k = fake_kin(betas)
    a = NM.nose_angle(k.splines, k.length_um, 0, 40, 80, fit)
    assert np.allclose(a, betas, atol=0.5)


def test_angle_does_not_depend_on_visible_length_or_heading():
    a1 = NM.nose_angle(fake_kin([30.0], 250.0).splines, [250.0], 0, 40, 80)
    a2 = NM.nose_angle(fake_kin([30.0], 800.0, phi0_deg=-130.0).splines, [800.0], 0, 40, 80)
    assert np.allclose(a1, 30.0, atol=0.5) and np.allclose(a2, 30.0, atol=0.5)


def test_dlc_angle_matches_the_spline_angle_on_the_same_points():
    k = fake_kin([-35.0, 15.0])
    p = NM.points_at(k.splines, k.length_um, [0, 40, 80])                  # (N, 3, 2) row, col
    kp = np.concatenate([p[..., ::-1].transpose(0, 2, 1), np.ones((2, 1, 3))], axis=1)   # [x, y, conf] x part
    assert np.allclose(NM.kp_angle(kp), [-35.0, 15.0], atol=0.5)


def test_qc_catches_flips_edges_and_short_centrelines():
    nc = Config().nose
    k = fake_kin([10.0] * 4)
    k.splines[1] = k.splines[1][::-1]                                       # head/tail flipped
    k.splines[2][:, 1] += (968 - 1 - 1.0) - k.splines[2][0, 1]             # nose 1 px from the right border
    k.length_um[3] = 60.0                                                   # shorter than back_um
    nose = worm(10.0)[0]
    kp = np.zeros((4, 3, 3))
    kp[:, 0, 0], kp[:, 1, 0], kp[:, 2, :] = nose[1], nose[0], 1.0
    kp[2, :2, 0] = k.splines[2][0, ::-1]
    Q = NM.qc(k.splines, k.length_um, kp, k.valid, nc)
    assert Q.ok.tolist() == [True, False, False, False]
    assert not Q.dlc_agrees[1] and not Q.off_edge[2] and not Q.long_enough[3]


def test_frequency_and_amplitude_of_a_known_wiggle():
    rng = np.random.default_rng(0)
    t = np.arange(0, 90, 1 / FS)
    f0, A = 0.7, 25.0
    beta = 8.0 + A * np.sin(2 * np.pi * f0 * t) + rng.normal(0, 1.0, t.size)
    k = fake_kin(beta)
    nm = NM.compute(k, Config())
    core = slice(int(10 * FS), -int(10 * FS))
    assert nm.ok.all()
    assert abs(np.nanmedian(nm.env[core]) - A) < 0.1 * A
    for c in ('f_hilb', 'f_spec', 'f_zc'):
        assert abs(np.nanmedian(getattr(nm, c)[core]) - f0) < 0.05, c
    H = nm.halves
    assert abs(H.freq_hz.median() - f0) < 0.05
    assert (np.abs(H.peak_deg) > 0.8 * A).mean() > 0.9
    assert set(H.side.unique()) == {-1, 1}


def test_a_still_nose_has_no_frequency():
    rng = np.random.default_rng(1)
    beta = 12.0 + rng.normal(0, 0.5, int(60 * FS))                          # held bend + jitter
    nm = NM.compute(fake_kin(beta), Config())
    assert not nm.bending.any()
    assert np.isnan(nm.f_spec).all() and np.isnan(nm.f_hilb).all()
    assert abs(np.nanmedian(nm.deg) - 12.0) < 0.5                           # the held angle itself survives


def test_gaps_are_nan_and_short_gaps_do_not_split():
    t = np.arange(0, 60, 1 / FS)
    k = fake_kin(20 * np.sin(2 * np.pi * 0.5 * t))
    k.valid[300:303] = False                                                # 0.15 s: bridged
    k.valid[600:700] = False                                                # 5 s: splits
    nm = NM.compute(k, Config())
    assert np.isnan(nm.deg[~k.valid]).all() and np.isnan(nm.env[~k.valid]).all()
    assert np.isfinite(nm.bp[290:300]).all() and np.isfinite(nm.bp[303:313]).all()


def test_aligned_puts_a_positive_bend_up():
    k = fake_kin([30.0, -30.0], phi0_deg=-75.0)
    nm = NM.compute(k, Config().with_(nose=dict(despike_frames=0, smooth_s=0)))
    A = F.aligned(k, nm, [0, 1])
    assert A[0, 0, 1] > 5 and A[1, 0, 1] < -5                              # nose tip (s = 0) above / below
    assert np.allclose(A[:, -1, 1], 0, atol=1.0)                           # the body behind lies on the x axis
