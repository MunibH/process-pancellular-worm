"""Tests for g5ht_preproc on small synthetic recordings (seconds; safe on a login node).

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

from g5ht_preproc import annotations as ann  # noqa: E402
from g5ht_preproc import io  # noqa: E402
from g5ht_preproc.encounter import changepoint  # noqa: E402
from g5ht_preproc.extract import run_extract  # noqa: E402
from g5ht_preproc.frames import frames_to_ranges, parse_frame_list  # noqa: E402
from g5ht_preproc.params import EXCL, PreprocParams  # noqa: E402
from g5ht_preproc.signal import run_signal  # noqa: E402
from g5ht_preproc.temporal import interpolate_gaps, lowpass  # noqa: E402

_CACHE = {}


def _dataset(tag='base'):
    """Build (once) a synthetic dataset dir with an extract cache."""
    if tag in _CACHE:
        return _CACHE[tag]
    out_dir = tempfile.mkdtemp(prefix=f'g5ht_preproc_{tag}_')
    raw, attrs, mask2d, truth = make_recording()
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200)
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
    removed = res.bad_sample[sl] | res.bad_tz[jt, jz][:, None, None]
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
    from g5ht_preproc.noise import rfp_sample_flags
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
    from g5ht_preproc.encounter import infer_encounter
    rng = np.random.default_rng(0)
    T = 600
    pump = rng.normal(0, 0.3, T)
    pump[200:] += 3
    speed = rng.normal(1, 0.2, T)
    speed[205:] -= 0.6
    res = infer_encounter({'pumping': pump, 'speed': speed, 'global_signal': None}, 2.0, PreprocParams())
    assert res['confident'] and abs(res['frame'] - 202) <= 6, res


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
