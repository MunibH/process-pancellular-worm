"""Synthetic tests of the DLC-based head/tail orientation check."""
import numpy as np

from g5ht_processing.nir import orient_check as oc
from g5ht_processing.nir.params import Params


def _synthetic(n=300, n_pts=51, seed=0):
    rng = np.random.default_rng(seed)
    splines, pf = [], np.zeros((n, 3, 3))
    for k in range(n):
        ang = 0.01 * k
        head = np.array([300.0, 400.0]) + 20 * np.array([np.sin(ang), np.cos(ang)])
        d = np.array([np.cos(ang), np.sin(ang)])          # body direction (row, col)
        s = head + np.outer(np.linspace(0, 250, n_pts), d)  # (row, col), head first
        splines.append(s)
        nose_rc = head + rng.normal(0, 3, 2)
        grind_rc = head + 60 * d + rng.normal(0, 3, 2)
        meta_rc = head + 30 * d
        for j, rc in enumerate((nose_rc, meta_rc, grind_rc)):
            pf[k, 0, j], pf[k, 1, j], pf[k, 2, j] = rc[1], rc[0], 0.99   # (x, y, conf)
    return splines, pf


def test_votes_and_viterbi_recover_injected_flips():
    splines, pf = _synthetic()
    truth = np.zeros(len(splines), bool)
    truth[100:160] = True                     # a run of flipped frames
    truth[220] = True                         # a single flipped frame (should also be caught: evidence is strong)
    for k in np.flatnonzero(truth):
        splines[k] = splines[k][::-1]
    # DLC glitches: a few frames where the nose is reported at the tail
    pf_noisy = pf.copy()
    for k in (30, 31, 250):
        pf_noisy[k, 0:2, 0] = splines[k][-1][::-1]
    p = Params()
    votes = oc.frame_votes(splines, pf_noisy, p.orient_margin_px, p.min_feat_conf)
    assert (votes["vote"].to_numpy()[100:160] > 0).all()
    flip = oc.decide_flips(votes, switch_penalty=p.orient_switch_penalty)
    assert flip[100:160].all()
    assert not flip[:100].any() and not flip[160:220].any()
    # isolated glitches (one or two frames of contrary evidence) do not flip
    assert not flip[30] and not flip[31] and not flip[250]


def test_viterbi_basic():
    keep = np.array([1, 1, 0, 0, 0, 1, 1], float)
    flipv = np.array([0, 0, 1, 1, 1, 0, 0], float)
    assert oc.viterbi_flips(keep, flipv, switch_penalty=1.0).tolist() == [False, False, True, True, True, False, False]
    # a single contrary vote is overridden by a large switch penalty
    keep2 = np.ones(7); keep2[3] = 0
    flip2 = np.zeros(7); flip2[3] = 1
    assert not oc.viterbi_flips(keep2, flip2, switch_penalty=4.0).any()


def test_check_in_memory_applies_and_refreshes():
    from g5ht_processing.nir.segment import compute_tangent_angles

    splines, pf = _synthetic(n=120)
    n = len(splines)
    truth = np.zeros(n, bool); truth[40:80] = True
    for k in np.flatnonzero(truth):
        splines[k] = splines[k][::-1]
    rez = {"splines": splines, "pos_feature": pf, "frame_indices": list(range(n)),
           "widths": [np.linspace(1, 2, 51) for _ in range(n)],
           "intensity_profiles": [np.linspace(0, 1, 51) for _ in range(n)],
           "normals": [np.tile([0.0, 1.0], (51, 1)) for _ in range(n)],
           "perp_endpoints": [np.zeros((51, 2, 2)) for _ in range(n)],
           "angles": [compute_tangent_angles(s) for s in splines],
           "flipped": np.zeros(n, bool), "valid_mask": np.ones(n, bool)}
    votes = oc.check_in_memory(rez, Params(), apply=True, verbose=False)
    assert votes["applied_flip"].to_numpy()[40:80].all()
    assert rez["flipped"][40:80].all() and not rez["flipped"][:40].any()
    # after the fix every frame has the nose at index 0
    v2 = oc.frame_votes(rez["splines"], pf, 15.0, 0.5)
    assert (v2["vote"].to_numpy() < 0).all()
    assert "posture" in rez and "angle_matrix" in rez and np.array_equal(rez["auto_flips"], np.arange(40, 80))
