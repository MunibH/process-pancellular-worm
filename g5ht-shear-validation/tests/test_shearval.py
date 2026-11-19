"""Convention and recovery tests on synthetic blob volumes (no data needed, a few seconds)."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from shearval import RFP, run_method
from shearval.pairwise import _params_from_affine_xy, ecc_pair, pc_pair, prep
from shearval.synthetic import apply_truth, correction_error, random_truth, truth_error_floor
from shearval.transforms import _cv_matrix, rigid_src, warp_rigid


def blob_volume(nz=31, h=192, w=256, n=250, seed=0):
    """Elongated 'worm' of Gaussian nuclei spread through z."""
    rng = np.random.default_rng(seed)
    v = np.zeros((nz, 2, h, w), np.float32)
    ys = rng.normal(h / 2, 18, n)
    xs = rng.uniform(40, w - 40, n)
    zs = rng.uniform(0, nz - 1, n)
    amp = rng.uniform(300, 1500, n)
    yy, xx = np.mgrid[0:h, 0:w]
    for z in range(nz):
        img = np.zeros((h, w), np.float32)
        for y, x, zc, a in zip(ys, xs, zs, amp):
            wz = np.exp(-0.5 * ((z - zc) / 1.5) ** 2)
            if wz < 0.05:
                continue
            img += a * wz * np.exp(-0.5 * (((yy - y) ** 2 + (xx - x) ** 2) / 2.5 ** 2))
        v[z, RFP] = img + 20
        v[z, 0] = 0.5 * img
    return v


@pytest.fixture(scope="module")
def vol():
    return blob_volume()


def test_warp_matches_ndi_shift(vol):
    img = vol[10, RFP]
    a = warp_rigid(img, (0.0, 3.0, -5.0), (0, 0), order=1)
    b = ndi.shift(img, (3.0, -5.0), order=1)
    assert np.abs(a - b)[10:-10, 10:-10].max() < 1e-2 * img.max()


def test_cv_matrix_roundtrip():
    p = np.array([0.1, 2.0, -3.0])
    c = (50.0, 70.0)
    M = _cv_matrix(p, c)
    back = _params_from_affine_xy(M[:, :2], M[:, 2], c)
    assert np.allclose(back, p)
    pts = np.array([[10.0, 20.0], [60.0, 90.0]])
    src_xy = pts[:, ::-1] @ M[:, :2].T + M[:, 2]
    assert np.allclose(src_xy[:, ::-1], rigid_src(p, c, pts))


def test_pc_pair_sign(vol):
    f = prep(vol[15, RFP], bin=1)
    m = prep(ndi.shift(vol[15, RFP], (-4.0, 6.0)), bin=1)
    params, w = pc_pair(f, m)
    assert np.allclose(params[1:], (4.0, -6.0), atol=0.3) and w > 0.8


def test_ecc_rotation(vol):
    c = (96.0, 128.0)
    p_true = np.array([np.radians(3), 2.0, -1.0])
    f = prep(vol[15, RFP], bin=1)
    from shearval.transforms import rot_yx
    yy, xx = np.mgrid[0:192, 0:256]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    # moving(q) = fixed(r) with q = src(r) => moving = fixed warped by the inverse; sample via inverse map
    R = rot_yx(p_true[0])
    inv = (pts - c + p_true[1:]) @ R + c          # r = R^T (q - c + s) + c
    m = ndi.map_coordinates(vol[15, RFP], inv.T, order=3).reshape(192, 256)
    params, w = ecc_pair(f, prep(m, bin=1), c)
    assert abs(np.degrees(params[0]) - 3) < 0.3
    assert np.allclose(params[1:], p_true[1:], atol=0.5)


@pytest.mark.parametrize("method", ["pc_chain", "pc_ls", "ecc_ls", "pc_template", "patch_ls"])
def test_methods_reduce_synthetic_error(vol, method):
    times = np.arange(len(vol)) * 0.013
    tr = random_truth(times, vol[:, RFP].max(0), amp_px=6, rot_deg=0.0, swing_deg=0.0, seed=1)
    sh = apply_truth(vol, tr, noise=0.5, seed=1)
    pts = np.argwhere(vol[:, RFP].max(0) > 200).astype(float)[::7]
    base = np.sqrt((truth_error_floor(tr, pts) ** 2).mean())
    r = run_method(method, sh, warp=False)
    err = np.sqrt((correction_error(r, tr, pts) ** 2).mean())
    # ecc is pulled by content change between planes (see pairwise.ecc_pair), hence the looser bound
    assert err < (0.6 if method == "ecc_ls" else 0.35) * base, (method, err, base)


def test_notebook_api_smoke(vol):
    """Every call the notebook makes (except nd2 I/O, elastix and the widget), on synthetic data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import shearval as sv
    from shearval import ShearResult
    from shearval import synthetic as syn
    from shearval.methods import _prepped, pairwise_ls
    from shearval.metrics import compare
    from shearval.pairwise import scale_params
    from shearval.viz import compare_volumes, plot_adjacent_ncc, plot_benchmark, plot_field, plot_trajectories

    times = np.arange(len(vol)) * 0.013
    tr = syn.random_truth(times, vol[:, RFP].max(0), amp_px=5, rot_deg=1, swing_deg=4, seed=3)
    raw = syn.apply_truth(vol, tr, noise=1.0, seed=3)
    results = {"raw": ShearResult("raw", raw, np.zeros((len(raw), 3)), (0, 0)),
               "pipeline (disk)": ShearResult("pipeline (disk)", raw.copy(), None, (0, 0))}
    for m in ["pc_chain", "pc_ls", "patch_ls"]:
        results[m] = run_method(m, raw)
    compare_volumes(results, z=None, slab=12)
    compare_volumes(results, z=len(raw) // 2, crop=((40, 150), (30, 220)))
    compare_volumes({"clean": vol, "sheared": raw, "pc_ls": results["pc_ls"]})
    traj = {k: v for k, v in results.items() if k not in ("raw", "pipeline (disk)")}
    plot_trajectories(traj, times)
    plot_adjacent_ncc({k: v for k, v in results.items() if k != "raw"}, raw=raw)
    df = compare(results)
    assert {"adj_ncc", "adj_ncc_min", "mip_sharp", "residual_px", "roughness_px", "runtime_s"} <= set(df.columns)
    plot_field(results["patch_ls"], z=2, raw=raw)

    pts = syn.eval_points(vol)
    assert np.isfinite(syn.correction_error(results["pc_ls"], tr, pts)).all()
    df_b = syn.benchmark(vol, times, ["pc_ls"], n_trials=1, amps=(3.0,), progress=False)
    assert {"amp_px", "method", "err_um", "err_max_px", "runtime_s"} <= set(df_b.columns)
    plot_benchmark(df_b)
    df_b.groupby(["amp_px", "method"])[["err_um", "err_max_px", "runtime_s"]].mean().unstack(0)

    @sv.register_method("_test_pc_smooth", bin=2, smooth=3.0)
    def _m(stack, channel=sv.RFP, bin=2, smooth=3.0, **_):
        P = _prepped(stack, channel, bin, sigma=1.0, compress="sqrt")
        p, w, info = pairwise_ls(P, None, pc_pair, offsets=(1,), est_kw=dict(max_shift=20),
                                 smooth=smooth, huber=1.5, dims=(1, 2))
        return dict(params=scale_params(p, bin), weights=w, info=info)

    compare({"pc_ls": results["pc_ls"], "mine": run_method("_test_pc_smooth", raw)})
    sv.methods.METHODS.pop("_test_pc_smooth")
    plt.close("all")
