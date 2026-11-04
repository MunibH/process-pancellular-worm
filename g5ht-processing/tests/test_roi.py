"""labelme json -> roi.tif round trip with the fixed canonical label order (safe on a login node)."""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import tifffile

from g5ht_processing.common.datasets import Dataset
from g5ht_processing.export import roi as R
from g5ht_processing.preproc.access import ROI_LABELS, load_roi, normalize_roi_labels


def _fake_dataset():
    d = tempfile.mkdtemp(prefix='g5ht_roi_')
    ds_dir = os.path.join(d, 'date-20260101_strain-ISg5HT_condition-test_worm001')
    os.makedirs(os.path.join(ds_dir, 'fixed_png'))
    Z, H, W = 4, 40, 60
    vol = np.random.default_rng(0).integers(0, 400, (Z, 2, H, W)).astype(np.uint16)
    tifffile.imwrite(os.path.join(ds_dir, 'fixed_0010.tif'), vol)
    return Dataset(ds_dir + '.nd2'), (Z, H, W)


def _square(x0, y0, s):
    return [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]]


def test_build_roi_fixed_order():
    ds, (Z, H, W) = _fake_dataset()
    # z1: nerve ring (short label 'NR') ; z2: metacorpus + procorpus ; z3: unknown extra label
    labels = {1: [('NR', _square(5, 5, 10))], 2: [('metacorpus', _square(30, 10, 8)), ('procorpus', _square(45, 20, 6))],
              3: [('extra_thing', _square(2, 2, 5))]}
    for z, shapes in labels.items():
        with open(ds.path('fixed_png', f'fixed_z{z:02d}.json'), 'w') as f:
            json.dump({'shapes': [{'label': l, 'points': p, 'shape_type': 'polygon'} for l, p in shapes]}, f)
    out = R.build_roi_tif(ds)
    roi, names = load_roi(ds.dir)
    assert roi.shape == (Z, H, W) and roi.dtype == np.uint8
    assert names[:len(ROI_LABELS)] == ROI_LABELS and names[-1] == 'extra_thing'
    assert roi[1, 8, 8] == ROI_LABELS.index('nerve_ring') + 1
    assert roi[2, 14, 34] == ROI_LABELS.index('metacorpus') + 1
    assert roi[2, 23, 48] == ROI_LABELS.index('procorpus') + 1
    assert roi[3, 4, 4] == len(ROI_LABELS) + 1
    assert roi[0].max() == 0
    # idempotent + force
    assert R.build_roi_tif(ds) == out
    R.build_roi_tif(ds, force=True)
    with tifffile.TiffFile(out) as tif:
        assert tif.imagej_metadata['Labels'][:3] == ROI_LABELS[:3]


def test_normalize_roi_labels_legacy():
    roi = np.zeros((2, 3, 3), np.uint8)
    roi[0, 0, 0], roi[1, 1, 1] = 1, 2
    assert normalize_roi_labels(roi, ['NR', 'NR', 'MC', '', 'None']) == ['nerve_ring', 'metacorpus']
    assert normalize_roi_labels(roi, None) == ['roi_1', 'roi_2']


def test_export_png_and_overlay():
    ds, (Z, H, W) = _fake_dataset()
    out = R.export_fixed_png(ds)
    import imageio.v3 as iio
    im = iio.imread(os.path.join(out, 'fixed_z00.png'))
    assert im.shape == (H, W) and im.dtype == np.uint8 and os.path.exists(os.path.join(out, 'README.txt'))
    with open(ds.path('fixed_png', 'fixed_z01.json'), 'w') as f:
        json.dump({'shapes': [{'label': 'nerve_ring', 'points': _square(5, 5, 10), 'shape_type': 'polygon'}]}, f)
    R.build_roi_tif(ds)
    assert os.path.exists(R.check(ds))
