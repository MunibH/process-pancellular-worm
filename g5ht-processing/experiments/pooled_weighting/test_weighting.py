"""Synthetic checks of the pooled-weighting experiment (known ground truth; seconds, login-node safe).

    python experiments/pooled_weighting/test_weighting.py        (or pytest on this file)

What is asserted is only what must hold whatever the answer to the experiment is: the 'uniform'
scheme rebuilds the pipeline's pooled product, and every scheme returns a sane signal. The error
of each scheme against the truth is PRINTED, not asserted: that is the experiment's result.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, HERE)

from synthetic import make_recording  # noqa: E402

import weighting as WG  # noqa: E402
from g5ht_processing.preproc import annotations as ann  # noqa: E402
from g5ht_processing.preproc.extract import run_extract  # noqa: E402
from g5ht_processing.preproc.params import PreprocParams  # noqa: E402
from g5ht_processing.preproc.signal import run_signal  # noqa: E402

_CACHE = {}


def _dataset(tag, **kw):
    if tag not in _CACHE:
        out_dir = tempfile.mkdtemp(prefix=f'g5ht_weighting_{tag}_')
        raw, attrs, mask2d, truth = make_recording(**kw)
        p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                          bg_column_px=15)
        run_extract(out_dir, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
        ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(raw.shape[0]) / 2.0)
        run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
        _CACHE[tag] = (out_dir, truth, WG.pooled_variants(out_dir, n_jobs=2, verbose=False))
    return _CACHE[tag]


def _truth_ap(truth, b=3):
    s = truth['s']
    T, Z, H, W = s.shape
    return s[:, :, :H // b * b, :W // b * b].reshape(T, Z, H // b, b, W // b, b).mean(axis=(1, 2, 3, 5))     # (T, Wb)


def test_uniform_scheme_reproduces_the_pipeline():
    for tag, kw in (('bright', {}), ('dim', {'gain': 0.02})):
        out_dir, truth, res = _dataset(tag, **kw)
        pp = res['pp']
        a, b = np.asarray(pp.pooled_kymo_ap_t, float), res['schemes']['uniform']['pooled_kymo_ap_t']
        assert (np.isfinite(a) == np.isfinite(b)).all(), tag
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-4), (tag, np.nanmax(np.abs(a - b)))
        assert (np.asarray(pp.pooled_valid) == res['schemes']['uniform']['pooled_valid']).all()
        m = WG.metrics(res)
        assert m['_check']['uniform_reproduces_pipeline_max_abs_diff'] < 1e-4 and m['_check']['finite_mismatch_frac'] == 0


def test_weights_are_what_the_docstring_says():
    g = np.array([[0.0, 1.0, 10.0, 100.0]], np.float32)
    var = 4.0 + 1.0 * g
    v = np.array([[False, False, True, True]])
    assert (WG.voxel_weights('uniform', g, var, v) == 1).all()
    w = WG.voxel_weights('snr', g, var, v)[0]
    assert w[0] == 0 and w[1] < w[2] < w[3] and abs(w[3] - 1) < 1e-6                 # dim voxels count less
    assert np.allclose(WG.voxel_weights('snr', g, 1.0 * g + 1e-12, v)[0][1:], 1, atol=1e-3)   # pure shot noise -> uniform
    assert WG.voxel_weights('cut2', g, var, v)[0].tolist() == [0, 0, 1, 1]            # sqrt(5)/1 > 2, sqrt(14)/10 < 2
    assert WG.voxel_weights('valid_only', g, var, v)[0].tolist() == [0, 0, 1, 1]


def test_every_scheme_recovers_the_step_and_report_errors():
    print()
    for tag, kw in (('bright', {}), ('dim', {'gain': 0.02})):
        out_dir, truth, res = _dataset(tag, **kw)
        pp = res['pp']
        ok = np.asarray(pp.frame_ok, bool)
        tru = _truth_ap(truth)
        m = WG.metrics(res)
        cols = np.logical_and.reduce([np.asarray(pp.ap_valid, bool)] + [r['pooled_ap_valid'] for r in res['schemes'].values()])
        print(f'synthetic {tag}: RMS error of the A-P profile against the truth ({int(cols.sum())} common columns)')
        for s in ('voxel_mean',) + WG.SCHEMES:
            K = np.asarray(pp.kymo_ap_t, float) if s == 'voxel_mean' else res['schemes'][s]['pooled_kymo_ap_t']
            err = float(np.sqrt(np.nanmean((K[ok][:, cols] - tru[ok][:, cols]) ** 2)))
            print(f"   {s:11s} error {err:.4f}   noise {m[s]['kymo_noise_common']:.4f}   footprint {100 * m[s]['footprint_valid_frac']:5.1f}%"
                  f"   A-P {100 * m[s]['ap_valid_frac']:5.1f}%")
            assert np.isfinite(err) and err < 0.25, (tag, s, err)
            post = np.nanmedian(K[110:140, 2:12])
            assert 0.25 < post < 0.8, (tag, s, post)                                  # the 0.5 step in the left half


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            failed += 1
            print(f'FAIL {fn.__name__}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
