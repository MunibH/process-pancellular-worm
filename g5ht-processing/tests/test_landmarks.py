"""Landmark presets, labelme parsing, z-lifting, TRE, and a tiny landmark-constrained elastix run
(synthetic, a few seconds; safe on a login node)."""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest
import tifffile

from g5ht_processing.common.datasets import Dataset
from g5ht_processing.registration import elastix_presets as P
from g5ht_processing.registration import landmarks as L


def test_landmark_preset_grammar():
    assert P.split_landmark_weight("ncc_g4_be0_lm0.1") == ("ncc_g4_be0", 0.1)
    assert P.split_landmark_weight("ncc_g4_be0") == ("ncc_g4_be0", None)
    base, flags = P.parse_preset("ncc_g6_be3_mask_lm1")
    assert base == "ncc_g6_be3" and {"mask", "lm1"} <= flags
    P.validate_preset("ncc_g4_be0_lm0.1>ncc_g10_be0_lm0.1")
    maps = P.preset_maps("ncc_g4_be1_lm0.5")
    assert len(maps) == 3 and P.maps_use_landmarks(maps)
    bs = maps[-1]
    assert bs["Metric"] == [P.NCC, "TransformBendingEnergyPenalty", P.LANDMARK_METRIC]
    assert bs["Metric1Weight"] == ["1"] and bs["Metric2Weight"] == ["0.5"]
    rigid = maps[0]
    assert rigid["Registration"] == ["MultiMetricMultiResolutionRegistration"]
    assert rigid["Metric"] == [P.NCC, P.LANDMARK_METRIC] and rigid["Metric1Weight"] == ["0.5"]
    assert not P.maps_use_landmarks(P.preset_maps("ncc_g4_be1"))


def test_lift_z_and_tre():
    vol = np.zeros((20, 30, 40), np.float32)
    vol[12, 10, 15] = 100
    from scipy.ndimage import gaussian_filter
    vol = gaussian_filter(vol, 1.5)
    assert abs(L.lift_z(vol, 15, 10) - 12) < 0.3
    disp = np.zeros((20, 30, 40, 3), np.float32)
    disp[..., 0] = 2.0                                   # T(p) = p + 2 voxels in x
    pf = np.array([[5.0, 5.0, 5.0]])
    assert np.allclose(L.tre_um(disp, pf, pf + [2, 0, 0]), 0)
    assert np.isclose(L.tre_um(None, pf, pf + [0, 0, 1])[0], 1.08)


def test_read_labelme_and_aliases():
    d = tempfile.mkdtemp(prefix="g5ht_lm_")
    ds = Dataset(os.path.join(d, "date-20260101_strain-x_condition-y_worm001.nd2"))
    os.makedirs(ds.path("landmarks", "png"))
    shapes = [{"label": "Nose", "points": [[3, 4]], "shape_type": "point"},
              {"label": "terminal_bulb", "points": [[30, 5]], "shape_type": "point"},
              {"label": "x", "points": [[0, 0], [1, 1]], "shape_type": "polygon"}]
    json.dump({"shapes": shapes}, open(ds.path("landmarks", "png", "f0012.json"), "w"))
    df = L.read_labelme(ds)
    assert df.name.tolist() == ["nose", "grinder"] and (df.frame == 12).all()
    with pytest.raises(KeyError):
        L.canonical("pharynx")


def test_landmarks_pull_registration():
    """A translated blob pair that NCC alone cannot disambiguate; landmarks fix the A-P shift."""
    pytest.importorskip("itk")
    from g5ht_processing.registration.elastix_register import register_volume

    Z, H, W = 8, 40, 80
    rng = np.random.default_rng(0)
    fixed = np.zeros((Z, 2, H, W), np.float32)
    yy, xx = np.mgrid[:H, :W]
    for cx in (20, 50):
        fixed[:, 1] += 1000 * np.exp(-((xx - cx) ** 2 + (yy - 20) ** 2) / 30)
    fixed[:, 1] += rng.normal(0, 5, (Z, H, W))
    moving = np.roll(fixed, 6, axis=3)
    mask = np.ones((H, W), bool)
    sp = np.array([0.36, 0.36, 1.08])
    pf = np.array([[20, 20, 4], [50, 20, 4]], float)
    pm = pf + [6, 0, 0]
    res = register_volume(fixed, moving, mask, mask, "affine_only_lm1", threads=2, warp_mask=False,
                          fixed_points_xyz=pf * sp, moving_points_xyz=pm * sp)
    assert res.info["n_landmarks"] == 2
    assert L.tre_um(res.displacement, pf, pm).max() < 0.5
