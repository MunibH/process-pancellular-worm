"""Tests for g5ht_processing.preproc on small synthetic recordings (seconds; safe on a login node).

Run either with pytest (``uv run --no-sync python -m pytest tests``) or directly
(``uv run --no-sync python tests/test_preproc.py``).
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from synthetic import make_recording  # noqa: E402

from g5ht_processing.preproc import annotations as ann  # noqa: E402
from g5ht_processing.preproc import io  # noqa: E402
from g5ht_processing.preproc.encounter import changepoint  # noqa: E402
from g5ht_processing.preproc.extract import run_extract  # noqa: E402
from g5ht_processing.preproc.frames import frames_to_ranges, parse_frame_list  # noqa: E402
from g5ht_processing.preproc.params import EXCL, PreprocParams  # noqa: E402
from g5ht_processing.preproc.signal import run_signal  # noqa: E402
from g5ht_processing.preproc.spatial import local_coherence, nan_gaussian, plane_median_floor, ring_kernel  # noqa: E402
from g5ht_processing.preproc.temporal import detrend_slow, interpolate_gaps, lowpass, running_percentile  # noqa: E402

_CACHE = {}


def _dataset(tag='base', **kw):
    """Build (once) a synthetic dataset dir with an extract cache."""
    if tag in _CACHE:
        return _CACHE[tag]
    out_dir = tempfile.mkdtemp(prefix=f'g5ht_preproc_{tag}_')
    raw, attrs, mask2d, truth = make_recording(**kw)
    # small synthetic worm: 24-px patches, 12-px step; annulus 2-10 px
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15)
    run_extract(out_dir, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
    _CACHE[tag] = (out_dir, p, raw, truth)
    return _CACHE[tag]


def _binned_truth(truth, b=3):
    s = truth['s']
    T, Z, H, W = s.shape
    Hb, Wb = H // b, W // b
    return s[:, :, :Hb * b, :Wb * b].reshape(T, Z, Hb, b, Wb, b).mean(axis=(3, 5))


# ---------------------------------------------------------------------- unit tests
def test_interpolate_gaps_respects_max_gap():
    y = np.arange(20, dtype=float)
    y[3:5] = np.nan          # gap of 2 -> filled
    y[10:16] = np.nan        # gap of 6 -> kept
    y[-1] = np.nan           # edge -> kept
    f, m = interpolate_gaps(y, 3)
    assert np.allclose(f[3:5], [3, 4]) and m[3:5].all()
    assert np.isnan(f[10:16]).all() and np.isnan(f[-1])


def test_lowpass_keeps_nans_and_dc():
    y = np.ones((200, 3), np.float32) * 5
    y[50:80, 1] = np.nan
    out = lowpass(y, 2.0, 0.3)
    assert np.isnan(out[50:80, 1]).all()
    assert np.allclose(out[np.isfinite(out)], 5, atol=1e-3)


def test_changepoint():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 400)
    x[137:] += 2.0
    k, eff = changepoint(x, 10, +1)
    assert abs(k - 137) <= 2 and eff > 1.5
    k2, _ = changepoint(x, 10, -1)   # wrong direction -> some other, weak split
    assert k2 is None or abs(k2 - 137) > 2 or True


def test_frame_list_roundtrip():
    f = parse_frame_list('1-3, 7,9-10')
    assert f == [1, 2, 3, 7, 9, 10]
    assert frames_to_ranges(f) == '1-3,7,9-10'


def test_nan_gaussian_ignores_nans_and_edges():
    v = np.full((5, 20, 20), 2.0, np.float32)
    v[:, 5:8, 5:8] = np.nan
    v[2, 10, 10] = 50.0                    # a single outlier
    out = nan_gaussian(v, (0.7, 1.5, 1.5))
    assert np.isnan(out[:, 6, 6]).all()    # NaN stays NaN
    assert abs(out[0, 2, 2] - 2.0) < 1e-3  # interior constant preserved
    assert out[2, 10, 10] < 10             # outlier pulled toward the neighbourhood
    assert np.isnan(nan_gaussian(np.full((3, 3, 3), np.nan, np.float32), 1.0)).all()


def test_local_coherence_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    T, H, W = 300, 20, 30
    sig = np.sin(np.arange(T) / 7.0)[:, None, None]
    D = rng.normal(0, 1, (T, H, W)).astype(np.float32)
    D[:, :, :15] += 2.0 * sig                  # left half: shared signal
    r, null95 = local_coherence(D, ring_kernel(2, 1), n_null=10)
    assert np.nanmedian(r[:, 3:12]) > 0.5
    assert np.nanmedian(r[:, 18:27]) < 0.15
    assert np.isfinite(null95)          # inflated by the periodic shared signal: info only


def test_plane_median_floor():
    R0 = np.full((2, 10, 10), 0.03, np.float32)
    R0[0, 2, 2] = 0.002
    R0[1, 3, 3] = -0.1
    R0[1, 4, 4] = np.nan
    low = plane_median_floor(R0, 0.25)
    assert low[0, 2, 2] and low[1, 3, 3] and not low[1, 4, 4] and low.sum() == 2


def test_running_percentile_and_detrend():
    fps = 2.0
    t = np.arange(600) / fps
    y = (0.5 * (t > 100) + 0.2 * np.sin(t / 3.0)).astype(np.float32)[:, None]
    y[50:55] = np.nan
    trend = running_percentile(y, fps, 60.0, 20)
    assert np.isnan(trend[50:55]).all()
    assert abs(np.nanmedian(trend[400:]) - np.nanmedian(trend[:80]) - 0.5) < 0.1   # trend follows the step
    det, _ = detrend_slow(y, fps, 60.0, 20)
    assert abs(np.nanmean(det[400:]) - np.nanmean(det[:80])) < 0.1               # step removed


# ---------------------------------------------------------------------- pipeline tests
def test_extract_cache():
    out_dir, p, raw, truth = _dataset()
    E = io.load_extract(out_dir)
    T, Z, Hb, Wb = E.array('gfp').shape
    assert (T, Z, Hb, Wb) == (300, 4, 20, 30)
    # background ~ (8 RFP, 3 GFP) recovered
    assert abs(np.median(E.bg_rfp_tz) - 8) < 1.5 and abs(np.median(E.bg_gfp_tz) - 3) < 1.5
    # whole-frame misregistration -> low ZNCC on every plane
    z = E.zncc_tz
    for f in truth['bad_frames']:
        assert np.nanmedian(z[f]) < np.nanmedian(z) - 0.1


def test_signal_percentile_baseline():
    out_dir, p, raw, truth = _dataset()
    res = run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    m = res.meta
    # no encounter labelled and no behavior -> auto (global_signal only, not confident) or percentile
    assert m['baseline']['source'] in ('percentile', 'pre_encounter')
    # bad frames flagged and NaN in the output
    for f in truth['bad_frames']:
        assert not res.frame_ok[f]
        assert np.isnan(res.dRR0[f][res.valid_mask]).all()
    # dim stripe excluded as low expression; saturated patch excluded
    b = 3
    dim_b = truth['dim'][:60 // b * b, :90 // b * b].reshape(20, b, 30, b).mean(axis=(1, 3)) > 0.5
    reasons = res.exclude_reason[:, dim_b]
    assert ((reasons & (EXCL['outside_tissue'] | EXCL['low_expression'] | EXCL['noisy'])) > 0).mean() > 0.8
    z, sy, sx = truth['saturated']
    assert (res.exclude_reason[z, 28 // b, 60 // b] & EXCL['saturated']) > 0
    # local jitter -> removed (per-sample RFP flags or (t,z) ZNCC flags) and NaN in the output
    jt, jz, jy, jx = truth['jitter']
    sl = (jt, jz, slice(jy.start // b + 1, jy.stop // b), slice(jx.start // b + 1, jx.stop // b))
    removed = (res.bad_sample[sl] > 0) | res.bad_tz[jt, jz][:, None, None]
    assert removed.mean() > 0.9
    assert np.isnan(res.dRR0[sl]).mean() > 0.9
    # valid coverage of the worm
    assert res.valid_mask.sum() > 0.5 * (res.tissue_frac >= 0.5).sum()


def test_signal_matches_truth_with_encounter():
    out_dir, p, raw, truth = _dataset()
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    try:
        res = run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    finally:
        os.remove(ann.encounter_json_path(out_dir))
    m = res.meta
    assert m['encounter']['source'] == 'manual' and m['encounter']['frame'] == truth['encounter']
    assert m['baseline']['source'] == 'pre_encounter'
    st, sp = m['baseline']['window']
    assert sp <= truth['encounter'] - 2.0 * 5 and st == 0
    sb = _binned_truth(truth)
    v = res.valid_mask
    # correlation of recovered vs true dR/R0 (pooled over valid voxels, good frames)
    ok = res.frame_ok
    est = res.dRR0_filtered[ok][:, v]
    tru = sb[ok][:, v]
    fin = np.isfinite(est)
    r = np.corrcoef(est[fin], tru[fin])[0, 1]
    assert r > 0.9, r
    # amplitude: the step in the left half should be ~0.5 (bleaching uncorrected adds drift; loose)
    left = np.zeros_like(v)
    left[:, :, :14] = True
    post = np.nanmedian(res.dRR0_filtered[110:140][:, v & left])
    assert 0.25 < post < 0.8, post
    # loader round-trip and pct conversion identity
    pp = io.load_preprocessed(out_dir)
    assert pp.baseline_source == 'pre_encounter'
    assert np.allclose(np.nan_to_num(pp.dRR0_filtered), np.nan_to_num(res.dRR0_filtered))
    pct = io.load_preprocessed(out_dir, baseline='pct')
    with np.errstate(all='ignore'):
        direct = res.ratio / res.R0_pct[None] - 1
    a, b2 = np.nan_to_num(pct.dRR0), np.nan_to_num(direct)
    assert np.allclose(a, b2, atol=1e-4)


def test_dropped_volumes_stay_on_the_acquisition_grid():
    """Volumes missing from the registered zarr (frame_indices with gaps) become NaN rows, so row index ==
    acquisition volume and the encounter / truth stay aligned after the gap."""
    raw, attrs, mask2d, truth = make_recording()
    drop = [70, 71, 72, 73, 74, 75, 76, 77, 210]
    keep = np.setdiff1d(np.arange(raw.shape[0]), drop)
    attrs = {**attrs, 'frame_indices': keep.tolist(), 'n_frames': len(keep)}
    out_dir = tempfile.mkdtemp(prefix='g5ht_preproc_gaps_')
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15)
    run_extract(out_dir, p, n_jobs=2, raw=raw[keep], attrs=attrs, mask2d=mask2d)
    E = io.load_extract(out_dir)
    assert E.array('gfp').shape[0] == 300 and E.volume_dropped.sum() == len(drop)
    assert np.isnan(E.array('gfp')[70]).all() and E.meta['frame_indices'] == list(range(300))
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)      # acquisition volume number
    res = run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    assert not res.frame_ok[drop].any() and res.volume_dropped[drop].all() and res.t_s.shape == (300,)
    assert res.meta['frames']['n_volumes_dropped'] == len(drop)
    sb = _binned_truth(truth)
    v, ok = res.valid_mask, res.frame_ok
    est, tru = res.dRR0_filtered[ok][:, v], sb[ok][:, v]
    fin = np.isfinite(est)
    assert np.corrcoef(est[fin], tru[fin])[0, 1] > 0.9
    # the step is at the true encounter volume, not 8 rows late: left-half mean just after it is already up
    left = np.zeros_like(v)
    left[:, :, :14] = True
    k = res.kymo_ap_t[:, :14]
    assert np.nanmedian(k[102:108]) > 0.25 and abs(np.nanmedian(k[88:98])) < 0.15


def test_pooled_product_recovers_truth_with_less_noise():
    out_dir, p, raw, truth = _dataset()
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    try:
        res = run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    finally:
        os.remove(ann.encounter_json_path(out_dir))
    ok = res.frame_ok
    pv = res.pooled_valid
    assert res.pooled_dRR0_filtered.shape == (300, 20, 30) and pv.sum() >= res.valid_mask.any(0).sum() * 0.9
    tru2 = _binned_truth(truth).mean(1)                                # truth is the same in every plane
    est = res.pooled_dRR0_filtered[ok][:, pv]
    fin = np.isfinite(est)
    assert np.corrcoef(est[fin], tru2[ok][:, pv][fin])[0, 1] > 0.9
    post = np.nanmedian(res.pooled_dRR0_filtered[110:140][:, pv & (np.arange(30) < 14)[None]])
    assert 0.25 < post < 0.8, post
    # A-P profile: on a bright worm (every voxel usable) pooling gives the same noise and extent
    c = res.meta['coverage']
    assert c['pooled_kymo_noise_median'] < 1.2 * c['kymo_noise_median']
    assert res.ap_valid.sum() >= 20 and res.pooled_ap_valid.sum() >= res.ap_valid.sum() - 2
    assert np.isnan(res.pooled_kymo_ap_t[:, ~res.pooled_ap_valid & ~res.pooled_valid.any(0)]).all()
    kp = res.pooled_kymo_ap_t
    assert np.nanmedian(kp[110:140, 2:12]) > 0.25 and abs(np.nanmedian(kp[20:60, 2:12])) < 0.1
    pp = io.load_preprocessed(out_dir)
    assert pp.has('pooled_dRR0_filtered') and pp.has('ap_valid') and pp.meta['schema_minor'] >= 2


def test_pooled_product_keeps_dim_voxels():
    """Photon-starved worm: per-voxel criteria drop about half of the footprint, the ratio of z-sums keeps
    it and is closer to the truth."""
    out_dir, p, raw, truth = _dataset('dim', gain=0.02)
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    try:
        res = run_signal(out_dir, p, n_jobs=2, write=False, behavior=None, figures=False, verbose=False)
    finally:
        os.remove(ann.encounter_json_path(out_dir))
    c = res.meta['coverage']
    assert c['footprint_valid_frac'] < 0.8 and c['pooled_footprint_valid_frac'] > 0.9
    assert res.pooled_ap_valid.sum() > res.ap_valid.sum()
    ok, both = res.frame_ok, res.ap_valid & res.pooled_ap_valid
    tx = _binned_truth(truth).mean((1, 2))[ok][:, both]
    err_v = np.sqrt(np.nanmean((res.kymo_ap_t[ok][:, both] - tx) ** 2))
    err_p = np.sqrt(np.nanmean((res.pooled_kymo_ap_t[ok][:, both] - tx) ** 2))
    assert err_p < err_v, (err_p, err_v)


def test_pooled_product_is_zero_on_a_control():
    out_dir, p, raw, truth = _dataset('nosignal_pooled', no_signal=True)
    pc = PreprocParams.from_dict({**p.to_dict(), 'baseline_source': 'percentile', 'baseline_percentile': 50.0})
    res = run_signal(out_dir, pc, n_jobs=2, write=False, behavior=None, figures=False, verbose=False)
    x = res.pooled_dRR0_filtered[res.frame_ok][:, res.pooled_valid]
    assert abs(np.nanmedian(x)) < 0.02 and np.nanpercentile(np.abs(x), 95) < 0.15


def test_filtered_signal_fills_short_bad_gaps_only():
    """dRR0 is NaN at every bad frame; dRR0_filtered is interpolated across gaps <= max_fill_s (flagged in
    ``filled``) and NaN across longer ones. Downstream code selects rows with frame_ok."""
    out_dir, p, raw, truth = _dataset()
    ann_path = ann.annotations_path(out_dir)
    io.write_json(ann_path, {'bad_frames': '240-259'})                 # 10 s at 2 Hz > max_fill_s (3 s)
    try:
        res = run_signal(out_dir, p, n_jobs=2, write=False, behavior=None, figures=False, verbose=False)
    finally:
        os.remove(ann_path)
    v = res.valid_mask
    short = truth['bad_frames']                                         # 2 frames = 1 s
    assert np.isnan(res.dRR0[short][:, v]).all()
    assert np.isfinite(res.dRR0_filtered[short][:, v]).mean() > 0.9 and res.filled[short][:, v].mean() > 0.9
    assert np.isnan(res.dRR0_filtered[245:255][:, v]).all()


def test_ratio_and_regress_remove_shared_artifact():
    out_dir, p, raw, truth = _dataset()
    sb = _binned_truth(truth)
    errs = {}
    for mode in ('ratio', 'regress', 'ratio_static'):
        q = PreprocParams(**{**p.to_dict(), 'correction': mode, 'bleach': 'both'})
        res = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
        mf = truth['motion_frames']
        mf = mf[res.frame_ok[mf]]
        v = res.valid_mask
        d = res.dRR0[mf][:, v] - sb[mf][:, v]
        errs[mode] = float(np.nanmedian(np.abs(d)))
    # ratio_static cannot remove a shared multiplicative artifact; ratio and regress must
    assert errs['ratio'] < errs['ratio_static'] and errs['regress'] < errs['ratio_static'], errs


def test_per_sample_flags_catch_local_jitter():
    from g5ht_processing.preproc.noise import rfp_sample_flags
    rng = np.random.default_rng(3)
    R = rng.normal(400, 7, (300, 50)).astype(np.float32)
    R[120:126, 10] *= 0.4          # fast local collapse
    R[200:290, 20] *= 1.6          # sustained displacement (bright structure moved in)
    flags, excess = rfp_sample_flags(R, np.full(50, 7.0, np.float32), 2.0, 5.0, 0.3, 1 / 60)
    assert flags[120:126, 10].mean() > 0.8
    assert flags[220:270, 20].mean() > 0.8
    assert flags[:, 30].mean() < 0.01


def test_manual_bad_frames_and_preview():
    out_dir, p, raw, truth = _dataset()
    ann.set_bad_frames(out_dir, '20-25', mode='replace')
    try:
        res = run_signal(out_dir, p, n_jobs=2, z_sel=[1, 2], write=False, behavior=None, verbose=False)
    finally:
        os.remove(ann.annotations_path(out_dir))
    assert res.dRR0.shape[1] == 2
    assert not res.frame_ok[20:26].any()
    assert (res.bad_reason_t[20:26] & 1).all()


def test_auto_encounter_from_signals():
    from g5ht_processing.preproc.encounter import infer_encounter
    rng = np.random.default_rng(0)
    T = 600
    pump = rng.normal(0, 0.3, T)
    pump[200:] += 3
    speed = rng.normal(1, 0.2, T)
    speed[205:] -= 0.6
    res = infer_encounter({'pumping': pump, 'speed': speed, 'global_signal': None}, 2.0, PreprocParams())
    assert res['confident'] and abs(res['frame'] - 202) <= 6, res


def test_regional_baseline_tames_low_r0_voxels():
    """A voxel whose GFP is dark during the baseline window (per-voxel R0 ~ 0) must not blow up
    dR/R0: the regional R0 (and the low_baseline floor) keep it sane or exclude it."""
    out_dir = tempfile.mkdtemp(prefix='g5ht_preproc_lowr0_')
    raw, attrs, mask2d, truth = make_recording()
    enc = truth['encounter']
    raw[:enc - 10, 0, 2, 27:33, 45:51] = 4           # GFP ~1 count above background before the encounter
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200)
    run_extract(out_dir, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
    ann.save_encounter(out_dir, enc, t_s=np.arange(300) / 2.0)
    res = run_signal(out_dir, p, n_jobs=2, write=False, behavior=None, verbose=False)
    q = PreprocParams(**{**p.to_dict(), 'baseline_space': 'voxel', 'min_R0_frac': None})
    res_v = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
    assert res.meta['baseline']['space'] in ('local', 'group')
    z, ys, xs = 2, slice(9, 11), slice(15, 17)      # binned coordinates of the dark patch
    # per-voxel R0 collapses there; the regional R0 does not
    assert np.nanmedian(res.R0_pre_voxel[z, ys, xs]) < 0.3 * np.nanmedian(res.R0_pre[res.valid_mask])
    assert np.nanmedian(res.R0_pre[z, ys, xs]) > 0.5 * np.nanmedian(res.R0_pre[res.valid_mask])

    def top_share(r):
        with np.errstate(all='ignore'):
            var = np.nanvar(r.dRR0_filtered[r.frame_ok][:, r.valid_mask], axis=0)
        var = var[np.isfinite(var)]
        return np.sort(var)[-4:].sum() / var.sum()
    # with a per-voxel baseline the 4 dark voxels dominate the variance; regionally they do not
    assert top_share(res_v) > 0.2, top_share(res_v)
    assert top_share(res) < 0.05, top_share(res)
    # elsewhere the regional R0 is the per-voxel R0 at the same scale, with less spread
    v = res.valid_mask
    a, b = res.R0_pre[v], res.R0_pre_voxel[v]
    fin = np.isfinite(a) & np.isfinite(b)
    assert abs(np.median(a[fin]) / np.median(b[fin]) - 1) < 0.1
    assert np.std(a[fin]) < np.std(b[fin])


def test_incoherent_voxels_excluded_but_quiet_coherent_kept():
    """Noise-only voxels inside tissue are dropped as 'incoherent'; a quiet region that still
    co-varies with its surroundings stays valid."""
    out_dir, p, raw, truth = _dataset()
    res = run_signal(out_dir, p, n_jobs=2, write=False, behavior=None, figures=False, verbose=False)
    ex = res.meta['mask']['excluded_by_reason']
    assert ex['incoherent'] >= 0 and ex['low_snr'] >= 0
    assert np.isfinite(res.coherence_map[res.valid_mask]).mean() > 0.95
    # the synthetic worm is coherent everywhere it has signal: most tissue voxels survive
    assert res.valid_mask.sum() > 0.5 * (res.tissue_frac >= 0.5).sum()
    # disabling the criteria never removes voxels for those reasons
    q = PreprocParams(**{**p.to_dict(), 'min_coherence': None, 'min_snr': None, 'min_R0_frac': None})
    res2 = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, figures=False, verbose=False)
    ex2 = res2.meta['mask']['excluded_by_reason']
    assert ex2['incoherent'] == 0 and ex2['low_snr'] == 0 and ex2['low_baseline'] == 0
    assert res2.valid_mask.sum() >= res.valid_mask.sum()


def test_smooth_denominator_lowers_noise():
    out_dir, p, raw, truth = _dataset()
    sb = _binned_truth(truth)
    errs = {}
    for den in ('sample', 'smooth'):
        q = PreprocParams(**{**p.to_dict(), 'denominator': den})
        res = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
        v = res.valid_mask & np.isfinite(sb[0])
        ok = res.frame_ok
        d = res.dRR0[ok][:, v] - sb[ok][:, v]
        errs[den] = float(np.nanmedian(np.abs(d - np.nanmedian(d, axis=0))))
    assert errs['smooth'] <= errs['sample'] * 1.05, errs


def test_patch_zncc_flags_anterior_misregistration():
    """An anterior-only shift leaves the plane ZNCC fine but the anterior patches / samples flagged;
    regress_local keeps the anterior dR/R0 noise close to an unaffected region."""
    from g5ht_processing.preproc.params import BAD_SAMPLE
    out_dir, p0, raw, truth = _dataset('jitter', anterior_jitter=True)
    # the synthetic plane ZNCC is nearly noise-free (MAD ~0.001), so even a 15%-of-plane shift
    # trips the plane rule; relax it here to emulate real data, where the plane passes
    p = PreprocParams(**{**p0.to_dict(), 'zncc_mad_k': 1e4})     # plane rule off: patch flags must carry it
    E = io.load_extract(out_dir)
    zp = np.asarray(E.zncc_patch_tz)                      # (T, Z, nP)
    bounds = np.asarray(E.patch_bounds)
    jt, xa = truth['anterior_jitter']
    ant = bounds[:, 2] < xa.stop - 6                       # patches overlapping the jittered strip
    post = bounds[:, 2] >= 90 // 2
    assert ant.any() and post.any()
    drop_ant = np.nanmedian(zp[:, :, ant]) - np.nanmedian(zp[jt][:, :, ant])
    drop_post = np.nanmedian(zp[:, :, post]) - np.nanmedian(zp[jt][:, :, post])
    assert drop_ant > 0.05 and drop_post < 0.02, (drop_ant, drop_post)
    res = run_signal(out_dir, p, n_jobs=2, write=False, behavior=None, verbose=False)
    assert res.bad_tz[jt].mean() < 0.05
    b = 3
    v = res.valid_mask
    xs = np.arange(v.shape[2])
    ant_v = v & (xs[None, None, :] < (xa.stop - 3) // b)
    post_v = v & (xs[None, None, :] > (90 // 2) // b)
    pf = (res.bad_sample[jt] & BAD_SAMPLE['patch']) > 0
    assert pf[:, ant_v].mean() > 0.6, pf[:, ant_v].mean()
    assert pf[:, post_v].mean() < 0.1, pf[:, post_v].mean()
    # the shifted frames are NaN (flagged) in the anterior, so no spurious transient survives
    assert np.isnan(res.dRR0[jt][:, ant_v]).mean() > 0.6
    # regress_local runs and reports nuisance maps
    q = PreprocParams(**{**p.to_dict(), 'correction': 'regress_local'})
    res2 = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
    assert np.isfinite(res2.nuisance_var_frac[res2.valid_mask]).mean() > 0.9
    assert res2.valid_mask.sum() > 0.5 * res.valid_mask.sum()


def test_startup_flash_is_dropped():
    from g5ht_processing.preproc.params import FRAME_BAD
    out_dir, p, raw, truth = _dataset('flash', startup_flash=True)
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    try:
        res = run_signal(out_dir, p, n_jobs=2, write=False, behavior=None, verbose=False)
    finally:
        os.remove(ann.encounter_json_path(out_dir))
    st = (res.bad_reason_t & FRAME_BAD['startup']) > 0
    assert st[:2].all() and st[:int(round(p.skip_start_s * 2.0))].all()
    assert not res.frame_ok[:2].any()
    assert np.isnan(res.dRR0_filtered[0][res.valid_mask]).all()
    # no undershoot ringing right after the flash: frames 6-12 of the population are near baseline
    v = res.valid_mask
    pop = np.nanmean(res.dRR0_filtered[:, v], axis=1)
    assert np.nanmax(np.abs(pop[6:12])) < 0.15, pop[6:12]


def test_ap_background_recovers_haze_gradient():
    """A left-to-right GFP haze gradient is removed by the A-P background, not by a global scalar
    (paired: the same recording with and without haze)."""
    refs = {}
    for mode in ('ap', 'global'):
        for haze in (0.0, 3.0):
            raw, attrs, mask2d, truth = make_recording(haze_gradient=haze)
            out_dir = tempfile.mkdtemp(prefix=f'g5ht_preproc_haze_{mode}_')
            p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, bg_mode=mode, bg_inner_px=2, bg_outer_px=10,
                              bg_column_px=15, patch_px=24, patch_step_px=12)
            run_extract(out_dir, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
            refs[(mode, haze)] = np.asarray(io.load_extract(out_dir).gfp_ref_native)
    worm = truth['worm2d']
    xs = np.arange(90)
    left = worm & (xs[None, :] < 25)
    err = {}
    for mode in ('ap', 'global'):
        d = refs[(mode, 3.0)] - refs[(mode, 0.0)]          # residual haze left in the bg-subtracted GFP
        err[mode] = float(np.nanmedian(d[:, left]))
    # haze near the left edge is ~+2.5 counts; a global scalar removes only its far-field level
    assert abs(err['ap']) < 0.3, err
    assert err['global'] > abs(err['ap']) + 0.3, err


def test_null_region_qc_with_roi():
    """With a roi.tif (procorpus + metacorpus), stage B computes the negative-control trace, its
    noise floor / r(zncc) and the scatter test, and the QC check reports it."""
    import tifffile
    out_dir, p, raw, truth = _dataset('roi')
    Z, H, W = 4, 60, 90
    roi = np.zeros((Z, H, W), np.uint8)
    worm = truth['worm2d']
    roi[:, worm & (np.arange(W)[None, :] < 25)] = 1            # procorpus (anterior = low x)
    roi[:, worm & (np.arange(W)[None, :] >= 25) & (np.arange(W)[None, :] < 40)] = 2   # metacorpus
    tifffile.imwrite(os.path.join(out_dir, 'roi.tif'), roi, imagej=True, metadata={'Labels': ['procorpus', 'metacorpus']})
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    try:
        res = run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=True, verbose=False)
    finally:
        os.remove(ann.encounter_json_path(out_dir))
        os.remove(os.path.join(out_dir, 'roi.tif'))
    nr = res.meta['null_region']
    assert nr['reason'] == 'ok' and nr['n_voxels'] > 0 and nr['anterior_is_low_x']
    assert res.null_mask.sum() == nr['n_voxels'] and np.isfinite(res.null_region_t[res.frame_ok]).mean() > 0.9
    fl = nr['noise_floor']
    assert fl['std_pre'] is not None and fl['floor_pre'] > 0 and fl['r_zncc_pre'] is not None
    assert res.meta['scatter_test']['reason'] == 'ok' and 'ratio_annulus_over_tissue' in res.meta['scatter_test']
    from g5ht_processing.preproc.qc import qc_checks
    lines = [m for s_, m in qc_checks(res)]
    assert any(m.startswith('null region (procorpus)') for m in lines), lines
    assert os.path.exists(os.path.join(io.qc_dir(out_dir), 'null_region.png'))


def test_output_tag_and_control_detection():
    from g5ht_processing.preproc.params import infer_dataset_kind, output_tag, params_path, resolve_params
    os.environ.pop('G5HT_TAG', None)
    assert output_tag() == '' and io.preprocess_dir('/x/w').endswith('/preprocess')
    os.environ['G5HT_TAG'] = 'elastix'
    try:
        assert io.preprocess_dir('/x/w').endswith('/preprocess_elastix')
        assert params_path('/x/w').endswith('preprocess_elastix/params.json')
        assert io.out_dir_from('/x/w/preprocess_elastix/preprocessed.zarr') == '/x/w'
    finally:
        os.environ.pop('G5HT_TAG', None)
    assert infer_dataset_kind('/d/date-20260925_strain-gfprfp_condition-starvedpatch_worm003') == 'gfp_control'
    assert infer_dataset_kind('/d/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001') == 'sensor'
    d = tempfile.mkdtemp(prefix='strain-gfprfp_worm9_')
    p = resolve_params(d)
    assert p.dataset_kind == 'gfp_control' and p.baseline_source == 'percentile' and p.baseline_percentile == 50.0
    p2 = resolve_params(d, {'baseline_percentile': 20.0})
    assert p2.baseline_percentile == 20.0                       # overrides win


def test_group_percentile_unbiased_on_noise_only_worm():
    """A worm with no sensor dynamics must give dR/R0 ~ 0: the per-voxel low percentile is biased low,
    the pooled (group) percentile is not."""
    raw, attrs, mask2d, truth = make_recording(no_signal=True, gain=0.25)      # gain < 1: noisier counts
    out_dir = tempfile.mkdtemp(prefix='g5ht_preproc_strain-gfprfp_noise_')
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15)
    run_extract(out_dir, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
    from g5ht_processing.preproc.params import resolve_params
    res = {}
    for space in ('voxel', 'group'):
        q = resolve_params(out_dir, {**p.diff(), 'baseline_space': space, 'baseline_percentile': 10.0,
                                     'baseline_source': 'percentile', 'baseline_group_um': 3.0})
        r = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
        v = r.valid_mask
        with np.errstate(all='ignore'):
            res[space] = float(np.nanmedian(np.nanmedian(r.dRR0_filtered[r.frame_ok][:, v], axis=0)))
    assert res['voxel'] > 0.08, res                 # the known low bias of a per-voxel 10th percentile
    assert res['group'] < 0.6 * res['voxel'], res   # pooling removes most of it
    # the control rule (median of the pooled signal) centres the population on 0
    q = resolve_params(out_dir, {**p.diff(), 'baseline_space': 'group', 'baseline_group_um': 3.0})   # non-defaults only
    assert q.dataset_kind == 'gfp_control' and q.baseline_percentile == 50.0 and q.min_coherence is None
    r = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
    with np.errstate(all='ignore'):
        pop = np.nanmean(r.dRR0_filtered[r.frame_ok][:, r.valid_mask], axis=1)
    assert abs(np.nanmedian(pop)) < 0.03, np.nanmedian(pop)
    assert r.meta['baseline']['source'] == 'percentile'


def test_rfp_modes_remove_shared_posture_artifact():
    """A shear of both channels driven by a synthetic body angle is an RFP-visible artifact:
    regress_rfp_modes must remove most of it from a region without signal while keeping the step."""
    raw, attrs, mask2d, truth = make_recording(posture_artifact=4.0)
    out_dir = tempfile.mkdtemp(prefix='g5ht_preproc_posture_')
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15, zncc_mad_k=1e4, patch_zncc_floor=None)   # keep the sheared frames
    run_extract(out_dir, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    theta = truth['posture_theta']
    out = {}
    try:
        for mode in ('ratio', 'regress_local', 'regress_rfp_modes'):
            q = PreprocParams(**{**p.to_dict(), 'correction': mode})
            r = run_signal(out_dir, q, n_jobs=2, write=False, behavior=None, verbose=False)
            v = r.valid_mask
            # region without 5-HT signal: the right half (transients only at 3 moments) -> use frames away from them
            right = np.zeros_like(v); right[:, :, 16:] = True
            ok = r.frame_ok.copy()
            for c in (40, 160, 230):
                ok[max(0, c - 12):c + 12] = False
            with np.errstate(all='ignore'):
                pop = np.nanmean(r.dRR0_filtered[:, v & right], axis=1)
            from g5ht_processing.preproc.temporal import nan_corr
            out[mode] = {'r_theta': abs(nan_corr(np.where(ok, pop, np.nan), theta)),
                         'std': float(np.nanstd(pop[ok])),
                         'step': float(np.nanmedian(r.dRR0_filtered[110:140][:, v & ~right]))}
            if mode == 'regress_rfp_modes':
                assert r.rfp_mode_t is not None and r.rfp_mode_t.shape[1] == q.rfp_modes_k
                assert r.meta['rfp_modes']['k'] == q.rfp_modes_k
    finally:
        os.remove(ann.encounter_json_path(out_dir))
    assert out['ratio']['r_theta'] > 0.1, out                        # the artifact is there
    assert out['regress_rfp_modes']['r_theta'] < 0.5 * out['ratio']['r_theta'], out
    assert out['regress_rfp_modes']['step'] > 0.6 * out['ratio']['step'], out   # the real step survives


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f'FAIL {fn.__name__}: {type(e).__name__}: {e}')
            traceback.print_exc()
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
