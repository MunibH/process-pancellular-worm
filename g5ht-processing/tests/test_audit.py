"""Tests of the preprocessing audit on a small synthetic recording (login-node safe).

Run with pytest or directly: ``python tests/test_audit.py``.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from synthetic import make_recording  # noqa: E402

from g5ht_processing.audit import metrics as M  # noqa: E402
from g5ht_processing.audit import run as R  # noqa: E402
from g5ht_processing.audit import variants as V  # noqa: E402
from g5ht_processing.preproc import annotations as ann  # noqa: E402
from g5ht_processing.preproc import io  # noqa: E402
from g5ht_processing.preproc.extract import run_extract  # noqa: E402
from g5ht_processing.preproc.params import PreprocParams, save_dataset_params  # noqa: E402
from g5ht_processing.preproc.signal import run_signal  # noqa: E402

_CACHE = {}


def _dataset():
    """A synthetic dataset laid out like a real one: registered zarr + mask on disk, production preprocess/."""
    if 'd' in _CACHE:
        return _CACHE['d']
    import tifffile
    import zarr
    raw, attrs, mask2d, truth = make_recording()
    out_dir = tempfile.mkdtemp(prefix='g5ht_audit_')
    a = zarr.open_array(os.path.join(out_dir, 'registered_finetuned.zarr'), mode='w', shape=raw.shape,
                        chunks=(1,) + raw.shape[1:], dtype=raw.dtype)
    a[...] = raw
    a.attrs.update({k: v for k, v in attrs.items() if k != 'source_zarr'})
    tifffile.imwrite(os.path.join(out_dir, 'fixed_mask_0000.tif'), mask2d.astype(np.uint8))
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15)
    save_dataset_params(out_dir, p)                                 # the dataset's own defaults (as params.json)
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(raw.shape[0]) / 2.0)
    run_extract(out_dir, p, n_jobs=2)
    run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    _CACHE['d'] = (out_dir, truth)
    return _CACHE['d']


def _load(out_dir, name):
    d = R.record_dir(out_dir, name)
    return json.load(open(os.path.join(d, 'metrics.json'))), np.load(os.path.join(d, 'arrays.npz'))


def test_catalogue_is_consistent():
    names = [v.name for v in V.all_variants()]
    assert len(names) == len(set(names)) and names[0] == 'default'
    for s in V.STEPS:
        assert s.variants and s.what and s.look_for and all(k in M.METRICS for k in s.metrics), s.key
        for v in s.variants:
            PreprocParams.from_dict({**PreprocParams().to_dict(), **v.overrides}).validate()
            assert v.kind in ('signal', 'extract', 'projection')
    assert V.get('bg_global').kind == 'extract' and V.get('corr_ratio').kind == 'signal'
    assert R.task_names()[-1] == R.PROJECTION_TASK and 'proj_zmax' not in R.task_names()
    assert R.task_names(['bleach']) == ['default', 'bleach_rfp', 'bleach_gfp', 'bleach_both']
    for k, (label, unit, direction, desc) in M.METRICS.items():
        assert label and desc and direction in (-1, 0, 1), k


def test_default_record_matches_the_pipeline_and_touches_nothing():
    out_dir, truth = _dataset()
    before = {f: os.path.getmtime(f) for f in glob.glob(os.path.join(out_dir, 'preprocess', '*'))}
    R.run_variant(out_dir, 'default', n_jobs=2)
    m, z = _load(out_dir, 'default')
    pp = io.load_preprocessed(out_dir)
    assert np.allclose(np.nan_to_num(z['kymo']), np.nan_to_num(pp.kymo_ap_t), atol=1e-5)
    assert (z['footprint'] == np.asarray(pp.valid_mask).any(0)).all() and (z['frame_ok'] == pp.frame_ok).all()
    assert abs(m['footprint_valid_frac'] - pp.meta['coverage']['footprint_valid_frac']) < 1e-9
    assert m['n_valid_voxels'] == int(np.asarray(pp.valid_mask).sum())
    assert {f: os.path.getmtime(f) for f in glob.glob(os.path.join(out_dir, 'preprocess', '*'))} == before
    assert not os.path.exists(os.path.join(R.record_dir(out_dir, 'default'), 'preprocessed.zarr'))
    # metrics are finite and sensible on the synthetic step (0.5 in the left half)
    for k in ('kymo_noise', 'global_noise', 'pre_std', 'response', 'response_over_pre_std', 'snr_median', 'voxel_noise',
              'bad_frame_frac', 'finite_frac', 'pre_median', 'pre_spread_voxels'):
        assert m[k] is not None and np.isfinite(m[k]), k
    assert abs(m['pre_median']) < 0.1 and m['response_over_pre_std'] > 2 and 0 < m['bad_frame_frac'] < 0.2
    assert set(m['sole_reason']) >= {'valid', 'noisy'} and 'pooled' in m and m['pooled']['kymo_noise'] > 0
    wins = json.load(open(os.path.join(R.audit_dir(out_dir), 'windows.json')))
    assert 'encounter' in wins and all(f'snip__{k}' in z.files for k in wins)
    w = wins['encounter']
    assert z['snip__encounter'].shape == (w['stop'] - w['start'], 20, 30) and w['start'] < truth['encounter'] < w['stop']
    # a second call is a no-op
    t = os.path.getmtime(os.path.join(R.record_dir(out_dir, 'default'), 'metrics.json'))
    R.run_variant(out_dir, 'default', n_jobs=2)
    assert os.path.getmtime(os.path.join(R.record_dir(out_dir, 'default'), 'metrics.json')) == t


def test_signal_and_extract_variants_change_what_they_should():
    out_dir, truth = _dataset()
    R.run_variant(out_dir, 'default', n_jobs=2)
    R.run_variant(out_dir, 'lp_none', n_jobs=2)
    R.run_variant(out_dir, 'bin5', n_jobs=2)
    md, _ = _load(out_dir, 'default')
    ml, zl = _load(out_dir, 'lp_none')
    mb, zb = _load(out_dir, 'bin5')
    assert ml['kymo_noise'] > 1.5 * md['kymo_noise']                        # unfiltered is noisier
    assert ml['_info']['overrides'] == {'lowpass_hz': None} and ml['_info']['params']['lowpass_hz'] is None
    assert mb['shape_tzhw'][2:] == [12, 18] and abs(mb['bin_um'] / md['bin_um'] - 5 / 3) < 1e-6
    assert zb['kymo'].shape == (300, 18) and mb['response'] is not None
    # the temporary stage-A cache is gone and production is untouched
    assert not glob.glob(os.path.join(out_dir, 'preprocess_audit_*')) and os.environ.get('G5HT_TAG') is None
    assert io.load_preprocessed(out_dir).shape[2:] == (20, 30)


def test_projection_records():
    out_dir, truth = _dataset()
    R.run_variant(out_dir, R.PROJECTION_TASK, n_jobs=2)
    pp = io.load_preprocessed(out_dir)
    mu, zu = _load(out_dir, 'proj_pooled_uniform')
    assert np.allclose(np.nan_to_num(zu['kymo']), np.nan_to_num(pp.pooled_kymo_ap_t), atol=1e-4)      # = pipeline pooled
    mv, zv = _load(out_dir, 'proj_voxel_mean')
    assert np.allclose(np.nan_to_num(zv['kymo']), np.nan_to_num(pp.kymo_ap_t), atol=1e-6)
    for n in [v.name for v in V.STEP_BY_KEY['projection'].variants]:
        m, z = _load(out_dir, n)
        assert m['kymo_noise'] > 0 and 0 < m['footprint_valid_frac'] <= 1 and z['snip__encounter'].shape[1:] == (20, 30), n
    assert _load(out_dir, 'proj_pooled_valid')[0]['frac_voxels_used'] < 1 <= mu['frac_voxels_used']
    assert _load(out_dir, 'proj_zmax')[0]['response'] >= mv['response'] - 0.02       # z-max is biased upward


def test_custom_run_and_status():
    out_dir, truth = _dataset()
    R.run_custom(out_dir, {'correction': 'ratio', 'lowpass_hz': 0.15}, n_jobs=2)
    m, z = _load(out_dir, 'custom')
    assert m['_info']['params']['correction'] == 'ratio' and m['_info']['kind'] == 'signal'
    st = R.status(out_dir, ['filter'])
    assert [r[1] for r in st][:2] == ['default', 'lp_none'] and all(isinstance(r[3], bool) for r in st)


def test_report_figures_and_snippet_movie():
    import imageio
    from g5ht_processing.audit import report
    out_dir, truth = _dataset()
    for n in ('default', 'lp_none'):
        R.run_variant(out_dir, n, n_jobs=2)
    R.run_variant(out_dir, R.PROJECTION_TASK, n_jobs=2)
    out = report.run_step(out_dir, 'filter', verbose=False)                 # only default + lp_none exist: still works
    for k in report.FIGURES:
        assert os.path.getsize(out[k]) > 4000, k
    r = imageio.get_reader(out['snip_encounter'])
    fr, n = r.get_data(3), r.count_frames()
    r.close()
    assert n == 60 and fr.shape[1] >= 180                                    # 30 s at 2 volumes/s; 2 tiles wide
    outp = report.run_step(out_dir, 'projection', movies=False, verbose=False)
    assert {'signal', 'kymograph', 'coverage', 'metrics'} <= set(outp)
    assert report.run_step(out_dir, 'bleach', movies=False, verbose=False).keys() >= {'signal'}       # default only
    R.run_custom(out_dir, {'lowpass_hz': 0.6}, n_jobs=2)
    assert 'kymograph' in report.run_step(out_dir, report.END_TO_END, movies=False, verbose=False)


def test_view_tables_summary_and_choices():
    from g5ht_processing.audit.view import Audit
    from g5ht_processing.common.datasets import Dataset
    out_dir, truth = _dataset()
    for n in ('default', 'lp_none'):
        R.run_variant(out_dir, n, n_jobs=2)
    A = Audit(Dataset(out_dir + '.nd2'))
    st = A.status(show=False)
    assert set(st['record']) <= {'done', 'MISSING', 'not run yet'} and (st['variant'] == 'lp_none').any()
    df = A.frame('filter')
    assert list(df.index[:2]) == ['default', 'no low-pass'] and 'kymo_noise' in df.columns
    assert df.loc['no low-pass', 'r_default'] > 0.9 and A.table('filter') is not None
    sm = A.summary()
    assert {'step', 'metric', 'best option', 'change vs default (%)'} <= set(sm.columns) and (sm['step'] == 'filter').any()
    ov = A.choose({'correction': 'corr_ratio', 'filter': 'lp_015'}, {'max_rel_noise': 1.2})
    assert ov == {'correction': 'ratio', 'lowpass_hz': 0.15, 'max_rel_noise': 1.2}
    cmds = A.commands({'lowpass_hz': None, 'correction': 'ratio'})
    assert '--set lowpass_hz=none --set correction=ratio' in cmds['audit (variant custom)'] and '--save-params' in list(cmds.values())[-1]
    for bad in ({'projection': 'proj_zmax'}, {'filter': 'corr_ratio'}):
        try:
            A.choose(bad)
            raise AssertionError('should have been refused')
        except (ValueError, KeyError):
            pass
    assert len(A.metric_glossary()) == len(M.METRICS)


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
