"""Synthetic tests of the NIR locomotion (world = stage - offset; facing grinder -> nose)."""
import numpy as np
import pytest

from g5ht_processing.nir import locomotion as loco
from g5ht_processing.nir.params import Params

FPS = 20.0
MM_PER_PX = 1 / 791
CENTER = (968 / 2, 732 / 2)


def _notebook_signed_velocity(pos, time_s, half_window=2):
    """Inline copy of working_with_g5ht_data.ipynb cell 5 (the reference convention)."""
    mc = pos["metacorpus"]
    facing = pos["nose"] - pos["grinder"]
    facing = facing / np.linalg.norm(facing, axis=1, keepdims=True)
    k = half_window
    vel, speed = np.full(len(time_s), np.nan), np.full(len(time_s), np.nan)
    dxy = (mc[2 * k:] - mc[:-2 * k]) / (time_s[2 * k:] - time_s[:-2 * k])[:, None]
    vel[k:-k] = np.einsum("ij,ij->i", dxy, facing[k:-k])
    speed[k:-k] = np.linalg.norm(dxy, axis=1)
    return vel, speed


def _worm(n, stage_fn, offset_fn, facing=(1.0, 0.0)):
    """Build stage (N,2) mm and pos_feature (N,3,3) for a worm with fixed body geometry.

    offset_fn(t) gives the in-frame pixel offset of the metacorpus from the frame centre (x, y).
    nose is 60 px ahead along `facing`, grinder 40 px behind (in pixel units; y down).
    """
    t = np.arange(n) / FPS
    stage = np.stack([stage_fn(t)[0], stage_fn(t)[1]], axis=1)
    off = np.stack(offset_fn(t), axis=1)                       # (N, 2) px, metacorpus
    f = np.asarray(facing, float)
    # world facing +x means the nose is at larger world x = smaller pixel x (world = stage - offset)
    nose_px = CENTER + off - 60 * f
    meta_px = CENTER + off
    grind_px = CENTER + off + 40 * f
    pf = np.zeros((n, 3, 3))
    for j, p in enumerate((nose_px, meta_px, grind_px)):
        pf[:, 0, j] = p[:, 0]
        pf[:, 1, j] = p[:, 1]
        pf[:, 2, j] = 1.0
    return t, stage, pf


def test_feat_to_world_sign():
    stage = np.array([[1.0, 2.0]])
    feat = np.array([[CENTER[0] + 100.0, CENTER[1]]])   # 100 px right of centre
    w = loco.feat_to_world(feat, stage, CENTER, MM_PER_PX)
    assert np.isclose(w[0, 0], 1.0 - 100 * MM_PER_PX)     # subtracted, not added
    assert np.isclose(w[0, 1], 2.0)


def test_stage_motion_forward_positive():
    n = 400
    v = 0.2  # mm/s, stage moves +x, worm facing +x in the world, no in-frame motion
    t, stage, pf = _worm(n, lambda t: (v * t, np.zeros_like(t)), lambda t: (np.zeros_like(t), np.zeros_like(t)))
    p = Params()
    out = loco.locomotion_from_raw(stage, pf, t, p)
    k = out["k_frames"]
    assert k == 20
    mid = slice(k, n - k)
    assert np.allclose(out["velocity"][mid], v, atol=1e-9)
    assert np.allclose(out["speed"][mid], v, atol=1e-9)
    assert np.isnan(out["velocity"][:k]).all() and np.isnan(out["velocity"][-k:]).all()
    assert not out["reversal_mask"].any()
    assert out["method"] == loco.METHOD and out["facing"] == "grinder->nose"


def test_in_frame_drift_recovers_truth_and_old_formula_fails():
    """Worm moves forward at 0.3 mm/s in the world while the stage only follows at 0.2 mm/s:
    the body drifts across the frame at 0.1 mm/s. World velocity must be 0.3 (stage + drift)."""
    n = 400
    v_stage, v_true = 0.2, 0.3
    drift_px_per_s = (v_true - v_stage) / MM_PER_PX
    # worm facing +x in the world moves to larger world x => appears at smaller pixel x over time
    t, stage, pf = _worm(n, lambda t: (v_stage * t, np.zeros_like(t)),
                         lambda t: (-drift_px_per_s * t, np.zeros_like(t)))
    out = loco.locomotion_from_raw(stage, pf, t, Params())
    k = out["k_frames"]
    assert np.allclose(out["velocity"][k:-k], v_true, atol=1e-9)
    # the old pipeline formula (stage + offset, then a compensating minus) gets the in-frame term wrong:
    feat, _ = loco.split_features(pf)
    old_world = stage[:, None, :] + (feat - np.asarray(CENTER)) * MM_PER_PX
    old_vel = np.gradient(old_world[:, 1], 1 / FPS, axis=0)
    old_facing = loco.unit_vectors(old_world[:, 1] - old_world[:, 2])   # grinder -> metacorpus
    old_signed = -np.einsum("ij,ij->i", old_vel, old_facing)
    assert np.allclose(old_signed[5:-5], v_stage - (v_true - v_stage), atol=1e-6)  # = 0.1, not 0.3


def test_confocal_clock_matches_notebook():
    rng = np.random.default_rng(0)
    n_vol = 300
    t = np.cumsum(np.full(n_vol, 0.533)) + rng.normal(0, 1e-3, n_vol)
    pos = {"metacorpus": np.cumsum(rng.normal(0, 0.01, (n_vol, 2)), axis=0)}
    heading = rng.normal(0, 1, (n_vol, 2))
    pos["grinder"] = pos["metacorpus"] - 0.03 * heading
    pos["nose"] = pos["metacorpus"] + 0.05 * heading
    out = loco.signed_velocity(pos, t, half_window_s=1.0)
    assert out["k"] == 2
    ref_v, ref_s = _notebook_signed_velocity(pos, t, 2)
    assert np.allclose(np.nan_to_num(out["velocity"]), np.nan_to_num(ref_v), atol=1e-9)
    assert np.allclose(np.nan_to_num(out["speed"]), np.nan_to_num(ref_s), atol=1e-9)
    assert np.array_equal(np.isnan(out["velocity"]), np.isnan(ref_v))


def test_reversal_mask_minimum_duration():
    t = np.arange(200) / FPS
    v = np.full(200, 0.1)
    v[50:60] = -0.05     # 0.5 s: too short
    v[100:125] = -0.05   # 1.25 s: a reversal
    v[150:170] = -0.001  # slow: above the -0.01 threshold
    m = loco.reversal_mask(v, t, thresh=-0.01, min_s=1.0)
    assert not m[50:60].any()
    assert m[100:125].all()
    assert not m[150:170].any()
    assert m.sum() == 25


def test_low_confidence_points_give_nan():
    n = 200
    t, stage, pf = _worm(n, lambda t: (0.2 * t, np.zeros_like(t)), lambda t: (np.zeros_like(t), np.zeros_like(t)))
    pf[80:90, 2, 0] = 0.1   # nose unreliable
    out = loco.locomotion_from_raw(stage, pf, t, Params(min_feat_conf=0.5))
    assert np.isnan(out["velocity"][80:90]).all()
    assert np.isfinite(out["velocity"][100:150]).all()
    assert out["feat_conf"].shape == (n, 3)


def test_interpolate_gaps_fills_short_runs_only():
    """Stage track NaN gaps <= max_gap are linearly filled; longer and edge gaps stay NaN."""
    from g5ht_processing.nir.locomotion import interpolate_gaps

    t = np.arange(20) * 0.05                       # 20 fps
    x = np.stack([t * 2.0, -t], axis=1)            # linear tracks, exact under interpolation
    x[3:5] = np.nan                                # 0.1 s gap  -> filled
    x[10:16] = np.nan                              # 0.3 s gap  -> too long for max_gap 0.2 s
    x[-1] = np.nan                                 # trailing   -> stays NaN
    y = interpolate_gaps(x, t, max_gap_s=0.2)
    assert np.allclose(y[3:5, 0], t[3:5] * 2.0) and np.allclose(y[3:5, 1], -t[3:5])
    assert np.isnan(y[10:16]).all() and np.isnan(y[-1]).all()
    assert np.allclose(y[:3], x[:3])
