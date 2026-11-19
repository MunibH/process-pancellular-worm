"""Synthetic-only tests (no data needed, < 1 min): geometry, methods, metrics, synthetic truth, batch and
the notebook's plotting calls."""
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

import splineval as sv
from splineval import batch, curves, metrics, stages, viz
from splineval import synthetic as syn
from splineval.io import PROCESSING_DIR


@pytest.fixture(scope="module")
def worm():
    return syn.make_worm(3, "tail", False)


@pytest.fixture(scope="module")
def ds():
    return syn.SyntheticDataset(n_frames=4, seed0=50, clip="tail", noise=True)


# --- curves ---------------------------------------------------------------------------------
def test_resample_and_turning():
    line = np.column_stack([np.zeros(100), np.arange(100.0)])
    P = curves.resample(line, 1.0)
    assert len(P) == 100 and np.allclose(P[0], line[0]) and np.allclose(P[-1], line[-1])
    assert np.allclose(curves.turning_angles(P, 5), 0)
    L = np.vstack([np.column_stack([np.zeros(100), np.arange(100.0)]), np.column_stack([np.arange(1, 11.0), np.full(10, 99.0)])])
    P = curves.resample(L, 1.0)                                   # 100 px straight, 90 deg corner, 10 px spur
    assert abs(curves.end_kink(P, 10, 40) - 90) < 5               # last 10 px vs the 40 before them
    assert abs(curves.end_kink(P, 10, 40, end=0)) < 5             # start end: straight


def test_align_orientation():
    P = np.column_stack([np.sin(np.linspace(0, 3, 200)) * 50, np.linspace(0, 300, 200)])
    Pn, Qn, flipped = curves.align_orientation(P, P[::-1], 64)
    assert flipped and curves.rms_distance(Pn, Qn) < 1e-9


# --- geometry ports ---------------------------------------------------------------------------
def test_angle_basis_partition_of_unity():
    from splineval.geom import angle_basis
    B, F = angle_basis(500)
    assert B.shape == (500, 14)
    assert np.allclose(B.sum(1), 1)
    a = np.sin(2 * np.pi * np.linspace(0, 1, 500))
    assert np.abs(B @ (F @ a) - a).max() < 0.02


def test_smooth_anglespace_keeps_ends():
    P = np.column_stack([30 * np.sin(np.linspace(0, 4, 400)), np.linspace(0, 400, 400)]) + 100
    Q = stages.smooth_anglespace(P, filt_k=5, closure="linear")
    assert np.linalg.norm(Q[0] - P[0]) < 1e-6 and np.linalg.norm(Q[-1] - P[-1]) < 1e-6
    assert curves.rms_distance(curves.resample_n(Q, 100), curves.resample_n(P, 100)) < 2.0


# --- methods ----------------------------------------------------------------------------------
@pytest.mark.parametrize("clip,noise", [("none", False), ("tail", False), ("tail", True), ("both", True)])
def test_methods_run(clip, noise):
    tr = syn.make_worm(7, clip, noise)
    for name in sv.list_methods():
        r = sv.run_method(name, tr.mask)
        assert r.pts.shape[1] == 2 and len(r.pts) >= 100, name
        step = np.linalg.norm(np.diff(r.pts, axis=0), axis=1)
        assert step.max() <= 4.0, (name, step.max())                     # ordered, no jumps
        inside = stages.largest_component(syn.morphology.isotropic_dilation(tr.mask, 8))
        for e in (r.pts[0], r.pts[-1]):
            assert inside[int(round(e[0])), int(round(e[1]))], (name, e)
        for k in ("n_points", "arc_len", "ext_len_0", "ext_len_1"):
            assert k in r.diag


def test_empty_mask():
    for name in sv.list_methods():
        r = sv.run_method(name, np.zeros((64, 64), bool))
        assert r.pts.shape == (0, 2) and r.diag["reason"] == "empty"


@pytest.mark.skipif(not (PROCESSING_DIR / "g5ht_processing").exists(), reason="g5ht-processing not found")
def test_baseline_equals_pipeline(worm):
    sp = sv.io.import_pipeline().spline
    seg = sp.get_dilated_seg(worm.mask, 8)
    nodes = sp.follow_nodes(sp.get_largest(sp.make_graph(sp.get_ske(seg, 40))))
    ref = np.asarray(nodes, float)
    got = sv.run_method("m0_baseline", worm.mask).pts
    assert np.array_equal(got, ref) or np.array_equal(got[::-1], ref)


# --- synthetic truth ----------------------------------------------------------------------------
def test_truth_error_on_truth(worm):
    e = syn.truth_error(worm.curve, worm)
    assert e["mean_dist"] < 0.5 and e["tip_err_head"] < 0.5 and e["end_tangent_err_head"] < 2


def test_baseline_falls_short_candidates_do_not():
    tr = syn.make_worm(11, "none", False)
    base = syn.truth_error(sv.run_method("m0_baseline", tr.mask).pts, tr)
    assert base["tip_err_head"] > 30                                      # erosion radius
    for name in ("m4_collar", "m6a_splprep", "m7_geodesic"):
        e = syn.truth_error(sv.run_method(name, tr.mask).pts, tr)
        assert e["tip_err_head"] < 8, (name, e["tip_err_head"])
        assert e["mean_dist"] < base["mean_dist"]


def test_benchmark_small():
    b = syn.benchmark(["m0_baseline", "m4_collar"], n_worms=1, clips=("tail",), noise=(False,))
    assert len(b) == 2 and {"tip_err_head", "runtime_s", "clip"} <= set(b.columns)


# --- metrics -----------------------------------------------------------------------------------
def test_metrics_detect_kink_and_shortfall(worm):
    T = worm.curve
    row = metrics.evaluate_frame(T, worm.mask, head_end=0)
    assert row["status"] == "ok" and row["off_mask_frac"] < 0.02
    assert row["tip_shortfall_head"] <= 2 and row["end_kink_10_head"] < 15
    # kinked copy: bend the last 15 px of the head by 45 deg
    K = T.copy()
    d = curves.unit(T[0] - T[15])
    ang = np.deg2rad(45)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    for j in range(15):
        K[j] = T[15] + (R @ d) * (15 - j)
    rk = metrics.evaluate_frame(K, worm.mask, head_end=0)
    assert rk["end_kink_10_head"] > 30 and abs(rk["mid_turn_p95"] - row["mid_turn_p95"]) < 2
    # shortened copy: head stops 50 px short
    S = T[50:]
    rs = metrics.evaluate_frame(S, worm.mask, head_end=0)
    assert 35 <= rs["tip_shortfall_head"] <= 60 and 35 <= rs["tip_reach_head"] <= 70


def test_extrapolation_replica(worm):
    pipe = sv.io.import_pipeline() if (PROCESSING_DIR / "g5ht_processing").exists() else None
    pts = worm.curve[::2]
    ext = curves.extrapolate_head(pts, nose_len=100, n_pts=11)
    assert ext is not None and ext.shape == (11, 2)
    assert np.linalg.norm(ext[-1] - pts[0]) < 6                 # smoothing spline ends are not pinned
    if pipe is not None:
        from scipy.interpolate import splev, splprep
        tck, _ = splprep(np.asarray(pts[:350]).T)
        length = pipe.warp.get_length(tck)
        y, x = splev(np.array([-100 / length]), tck)
        assert np.allclose(ext[0], [y[0], x[0]], atol=1e-6)


def test_temporal():
    P = np.column_stack([np.sin(np.linspace(0, 3, 200)) * 50, np.linspace(0, 300, 200)])
    t = metrics.evaluate_temporal([P, P[::-1], np.zeros((0, 2)), P])
    assert len(t) == 1 and t["temporal_rms"].iloc[0] < 1e-9 and bool(t["flipped"].iloc[0])


def test_aggregate(ds):
    rows = []
    for i in range(ds.n_frames):
        for name in ("m0_baseline", "m4_collar"):
            r = sv.run_method(name, ds.label(i))
            row = metrics.evaluate_frame(r.pts, ds.label(i), nose=ds.nose_click(i))
            row.update(dataset=ds.name, method=name, frame=i, runtime_s=r.runtime_s)
            rows.append(row)
    agg = metrics.aggregate(pd.DataFrame(rows))
    assert {"kink_rate", "shortfall_rate", "n"} <= set(agg.columns) and len(agg) == 2
    assert agg.loc[(ds.name, "m4_collar"), "tip_shortfall_max_med"] < agg.loc[(ds.name, "m0_baseline"), "tip_shortfall_max_med"]


# --- batch + notebook API smoke ------------------------------------------------------------------
def test_batch_and_plots(ds, tmp_path):
    methods = ["m0_baseline", "m4_collar"]
    df = batch.run_dataset(ds, methods, frames=[0, 1, 2], n_jobs=1, cache_dir=tmp_path, progress=False)
    assert len(df) == 6 and {"temporal_rms", "diag_ext_len_0", "vol"} <= set(df.columns)
    df2 = batch.run_dataset(ds, methods, frames=[0, 1, 2, 3], n_jobs=1, cache_dir=tmp_path, progress=False)
    assert len(df2) == 8                                                   # one new frame merged into the cache
    loaded = batch.load_results([ds.name], methods, cache_dir=tmp_path)
    assert len(loaded) == 8
    cur = batch.load_curves(ds.name, "m4_collar", cache_dir=tmp_path)
    assert set(cur) == {0, 1, 2, 3} and cur[0].shape[1] == 2
    agg = metrics.aggregate(df2)
    assert len(agg) == 2
    figs = [viz.compare_frame(ds, 0, methods), viz.ends_zoom(ds, 0, methods),
            viz.gallery(ds, [0, 1], lambda i: ds.stored_spline(i), ncols=2),
            viz.ecdf_grid(df2, ["end_kink_10_max", "tip_shortfall_max"]),
            viz.box_grid(df2, ["coverage"]), viz.plot_temporal(df2)]
    bench = syn.benchmark(methods, n_worms=1, clips=("tail",), noise=(False,))
    figs += [viz.plot_synthetic(bench), viz.plot_worst_synthetic(bench, "m4_collar", n=1)]
    assert len(viz.synthetic_table(bench)) == 2
    sweep = pd.DataFrame([dict(a=1, b=1, v=0.5), dict(a=2, b=1, v=0.7), dict(a=1, b=2, v=0.1), dict(a=2, b=2, v=0.3)])
    figs.append(viz.plot_sweep(sweep, "a", "b", "v"))
    assert viz.runtime_table(df2).shape[0] == 2
    path = viz.save(figs[0], "test_fig", fig_dir=tmp_path / "figs")
    assert os.path.exists(path)
    matplotlib.pyplot.close("all")
