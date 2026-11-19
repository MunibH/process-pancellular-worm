"""Tests for the recording review (figures, scorecard, movies) and the label hand-off, on synthetic data.

Run with pytest or directly: ``python tests/test_review_labels.py`` (seconds; safe on a login node).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from synthetic import make_recording  # noqa: E402

from g5ht_processing.preproc import annotations as ann  # noqa: E402
from g5ht_processing.preproc.extract import run_extract  # noqa: E402
from g5ht_processing.preproc.params import PreprocParams  # noqa: E402
from g5ht_processing.preproc.signal import run_signal  # noqa: E402

_CACHE = {}


def _recording():
    """A preprocessed synthetic recording with dropped volumes and its registered zarr (built once)."""
    if 'd' in _CACHE:
        return _CACHE['d']
    import zarr
    raw, attrs, mask2d, truth = make_recording()
    drop = [70, 71]
    keep = np.setdiff1d(np.arange(raw.shape[0]), drop)
    attrs = {**attrs, 'frame_indices': keep.tolist(), 'n_frames': len(keep)}
    out_dir = tempfile.mkdtemp(prefix='g5ht_review_')
    a = zarr.open_array(os.path.join(out_dir, 'registered_finetuned.zarr'), mode='w', shape=raw[keep].shape,
                        chunks=(1,) + raw.shape[1:], dtype=raw.dtype)
    a[...] = raw[keep]
    a.attrs.update({'frame_indices': keep.tolist()})
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15)
    run_extract(out_dir, p, n_jobs=2, raw=raw[keep], attrs=attrs, mask2d=mask2d)
    ann.save_encounter(out_dir, truth['encounter'], t_s=np.arange(300) / 2.0)
    run_signal(out_dir, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    _CACHE['d'] = (out_dir, drop)
    return _CACHE['d']


def test_review_figures_and_scorecard():
    from g5ht_processing.qc import recording
    out_dir, drop = _recording()
    sc = recording.run(out_dir, verbose=False)
    for k in recording.FIGURES:
        assert os.path.getsize(os.path.join(out_dir, 'review', f'{k}.png')) > 5000, k
    assert sc['verdict'] in ('PASS', 'WARN', 'FAIL') and sc["n_volumes"] == 300
    assert sc['n_volumes_dropped'] == len(drop) and sc['encounter_source'] == 'manual'
    assert 0.5 < sc['pooled_ap_valid_frac'] <= 1 and 0.5 < sc['pooled_footprint_valid_frac'] <= 1
    assert 'roi' in sc['labels_todo'] and 'encounter' not in sc['labels_todo']
    assert json.load(open(os.path.join(out_dir, 'review', 'scorecard.json')))['verdict'] == sc['verdict']
    # second call is a no-op while nothing changed
    assert recording.run(out_dir, verbose=False)['verdict'] == sc['verdict']
    df = recording.scorecard_table([out_dir, tempfile.mkdtemp(prefix='g5ht_empty_')])
    assert list(df['verdict'])[1] == 'MISSING' and isinstance(df['reasons'][0], str)


def test_review_movies_are_stamped_per_acquisition_volume():
    import imageio
    from g5ht_processing.qc import movies
    out_dir, drop = _recording()
    paths = movies.make_mip_movies(out_dir, fps=10, n_jobs=2, t_range=(60, 80), verbose=False)
    shapes = {}
    for k in movies.MOVIES:
        r = imageio.get_reader(paths[k])
        shapes[k] = r.get_data(0).shape
        n = r.count_frames()
        r.close()
        assert n == 20, (k, n)                      # 20 acquisition volumes, including the 2 dropped ones
    H, W, Z, zs = 60, 90, 4, 3
    mw = movies.MIN_WIDTH                                           # narrow frames are padded for the stamp
    assert abs(shapes['mip_z'][0] - (3 * H + 30)) <= 1 and shapes['mip_z'][1] == mw      # RFP+GFP, dR/R0, pooled
    assert abs(shapes['mip_y'][0] - (2 * Z * zs + 30)) <= 1
    assert shapes['mip_x'][1] == mw and abs(shapes['mip_x'][0] - (H + 30)) <= 1
    assert abs(shapes['mip_all'][0] - (2 * (H + Z * zs) + 30)) <= 1
    meta = json.load(open(os.path.join(out_dir, 'review', 'movies.json')))
    assert meta['rows']['mip_z'] == [movies.CHAN, movies.SIG, movies.POOLED] and meta['z_stretch'] == zs
    assert meta['dRR0_range'][0] == 0.0 and meta['layout'] == movies.LAYOUT
    # linear colour scale: negatives and 0 map to the same (darkest) colour, excluded voxels to grey
    lut = movies._sequential_lut()
    rgb = movies._signal_rgb(np.array([[-0.3, 0.0, 0.5, 1.0, np.nan]]), 1.0, lut)
    assert (rgb[0, 0] == rgb[0, 1]).all() and rgb[0, 2].sum() < rgb[0, 3].sum() and (rgb[0, 4] == movies.GREY).all()


def test_roi_movie_only_when_the_label_exists():
    import imageio
    import tifffile
    from g5ht_processing.preproc.access import ROI_LABELS
    from g5ht_processing.qc import movies
    out_dir, drop = _recording()
    roi_path = os.path.join(out_dir, 'roi.tif')
    if os.path.exists(roi_path):
        os.remove(roi_path)
    assert movies.make_roi_movie(out_dir, verbose=False) is None                 # no roi.tif -> skipped
    roi = np.zeros((4, 60, 90), np.uint8)
    roi[1:3, 20:40, 30:50] = ROI_LABELS.index('nerve_ring') + 1
    roi[0, 5:10, 5:10] = ROI_LABELS.index('procorpus') + 1
    tifffile.imwrite(roi_path, roi, imagej=True, metadata={'Labels': ROI_LABELS})
    assert movies.roi_mask(out_dir, 'NR').sum() == 2 * 20 * 20 and movies.roi_mask(out_dir, 'isthmus') is None
    path = movies.make_roi_movie(out_dir, fps=10, n_jobs=2, t_range=(60, 80), verbose=False)
    r = imageio.get_reader(path)
    fr, n = r.get_data(10), r.count_frames()
    r.close()
    assert n == 20 and os.path.basename(path) == 'mip_x_nerve_ring.mp4'
    info = json.load(open(os.path.join(out_dir, 'review', 'movies.json')))['mip_x_nerve_ring']
    assert info['n_native_voxels'] == 800 and info['crop_z'] == [0, 4] and info['crop_y_px'] == [16, 44]
    assert abs(fr.shape[0] - (28 * 4 + 30)) <= 1                                   # cropped to the ROI, 4x
    os.remove(roi_path)


def _fake_data_root():
    """Temporary DATA_ROOT with one dataset folder + .nd2 placeholder; returns (root, Dataset)."""
    from g5ht_processing.common import datasets, paths
    root = tempfile.mkdtemp(prefix='g5ht_root_')
    name = 'date-20990101_strain-test_worm001'
    os.makedirs(os.path.join(root, '20990101', name, 'nir'))
    os.makedirs(os.path.join(root, '20990101', name, 'fixed_png'))
    open(os.path.join(root, '20990101', name + '.nd2'), 'w').close()
    from pathlib import Path
    paths.DATA_ROOT = Path(root)
    os.environ['G5HT_HANDOFF_DIR'] = os.path.join(root, 'label_handoff')
    return root, datasets.Dataset.from_path(name)


def _pumps_csv(onsets_ms):
    return ('pumps.ordinal,pumps.onset,pumps.offset,pumps.code01,\n'
            + ''.join(f'{i},{int(t)},0,"",\n' for i, t in enumerate(onsets_ms))).encode()


def test_pumps_checks_and_import():
    from g5ht_processing.labels import handoff
    good = _pumps_csv(np.arange(40) * 250 + 300)                 # 4 Hz, milliseconds
    probs, info = handoff.check_pumps_csv(good, nir_duration_s=12)
    assert not any(p.startswith('REJECTED') for p in probs) and info['n_pumps'] == 40 and abs(info['mean_rate_hz'] - 4) < 0.1
    assert any('REJECTED' in p for p in handoff.check_pumps_csv(_pumps_csv(np.arange(40) * 0.25 + 0.3))[0])   # seconds
    assert any('REJECTED' in p for p in handoff.check_pumps_csv(b'a,b\n1,2\n')[0])                           # no column
    assert any('after the end' in p for p in handoff.check_pumps_csv(good, nir_duration_s=5)[0])
    root, ds = _fake_data_root()
    src = tempfile.mkdtemp(prefix='g5ht_src_')
    os.makedirs(os.path.join(src, ds.name))
    with open(os.path.join(src, ds.name, 'pumps.csv'), 'wb') as f:
        f.write(good)
    assert handoff.label_status(ds)['pumps'] == 'MISSING'
    assert handoff.import_pumps(src, dry_run=True)[0]['status'].startswith('would install') and not ds.exists('nir', 'pumps.csv')
    assert handoff.import_pumps(src)[0]['status'].startswith('installed')
    assert handoff.label_status(ds)['pumps'] == 'labelled' and handoff.import_pumps(src)[0]['status'] == 'unchanged'
    with open(os.path.join(src, ds.name, 'pumps.csv'), 'wb') as f:      # a changed file replaces it, old one backed up
        f.write(_pumps_csv(np.arange(30) * 300 + 300))
    assert handoff.import_pumps(src)[0]['status'].startswith('installed')
    backups = [os.path.join(dp, fn) for dp, _, fns in os.walk(os.path.join(root, 'label_handoff', 'backups')) for fn in fns]
    assert len(backups) == 1 and open(backups[0], 'rb').read() == good
    # the installed file is what the pipeline reads
    from g5ht_processing.nir.aggregate import load_pump_onsets
    assert len(load_pump_onsets(ds.path('nir', 'pumps.csv'))) == 30


def test_roi_checks_and_import_roundtrip():
    import imageio.v3 as iio
    import tifffile
    from g5ht_processing.labels import handoff
    root, ds = _fake_data_root()
    Z, H, W = 3, 40, 60
    tifffile.imwrite(ds.path('fixed_0005.tif'), (np.random.default_rng(0).random((Z, 2, H, W)) * 500).astype(np.uint16))
    zip_path = handoff.export([ds], 'roi', name='t')
    names = zipfile.ZipFile(zip_path).namelist()
    assert 'HOW_TO_LABEL.txt' in names and sum(n.endswith('.png') for n in names) == Z
    assert iio.imread(ds.path('fixed_png', 'fixed_z01.png')).shape == (H, W)
    assert handoff.pending([ds], 'roi') == [ds]
    poly = {'label': 'NR', 'points': [[10, 10], [30, 10], [30, 30], [10, 30]], 'shape_type': 'polygon'}
    good = {'shapes': [poly], 'imageHeight': H, 'imageWidth': W, 'imagePath': 'fixed_z01.png', 'imageData': 'xxxx'}
    assert handoff.check_roi_json(good, (H, W)) == []
    assert any('REJECTED' in p for p in handoff.check_roi_json({**good, 'imageHeight': 99}, (H, W)))
    assert any('REJECTED' in p for p in handoff.check_roi_json({**good, 'shapes': []}, (H, W)))
    assert any('unknown label' in p for p in handoff.check_roi_json({**good, 'shapes': [{**poly, 'label': 'blob'}]}, (H, W)))
    back = os.path.join(tempfile.mkdtemp(prefix='g5ht_back_'), 'back.zip')
    with zipfile.ZipFile(back, 'w') as z:                              # PowerShell-style backslash paths
        z.writestr(f'{ds.name}\\fixed_z01.json', json.dumps(good))
        z.writestr(f'{ds.name}\\fixed_z02.json', json.dumps({**good, 'imageHeight': 99}))
    rows = {r['file']: r['status'] for r in handoff.import_roi(back)}
    assert rows['fixed_z01.json'].startswith('installed') and rows['fixed_z02.json'].startswith('REJECTED')
    assert json.load(open(ds.path('fixed_png', 'fixed_z01.json')))['imageData'] is None
    roi = tifffile.imread(ds.path('roi.tif'))
    from g5ht_processing.preproc.access import ROI_LABELS
    assert roi.shape == (Z, H, W) and roi[1, 20, 20] == ROI_LABELS.index('nerve_ring') + 1 and roi[0].max() == 0
    assert handoff.label_status(ds)['roi'] == 'labelled' and handoff.pending([ds], 'roi') == []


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
