"""``common.recording.Recording`` on a small synthetic preprocessed dataset (built with g5ht-processing's test
helper; seconds; safe on a login node)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

from g5ht_analysis.common.paths import REPO_ROOT

_PROC_TESTS = os.path.join(REPO_ROOT, 'g5ht-processing', 'tests')
if _PROC_TESTS not in sys.path:
    sys.path.insert(0, _PROC_TESTS)

from synthetic import make_recording  # noqa: E402
from g5ht_processing.preproc.extract import run_extract  # noqa: E402
from g5ht_processing.preproc.params import PreprocParams  # noqa: E402
from g5ht_processing.preproc.signal import run_signal  # noqa: E402


@pytest.fixture(scope='module')
def out_dir():
    d = tempfile.mkdtemp(prefix='g5ht_recording_')
    raw, attrs, mask2d, truth = make_recording()
    p = PreprocParams(bg_dilate_px=2, ref_max_frames=200, patch_px=24, patch_step_px=12, bg_inner_px=2, bg_outer_px=10,
                      bg_column_px=15)
    run_extract(d, p, n_jobs=2, raw=raw, attrs=attrs, mask2d=mask2d)
    run_signal(d, p, n_jobs=2, write=True, behavior=None, figures=False, verbose=False)
    return d


def test_traces_columns_and_reversals(out_dir):
    from g5ht_analysis.common.recording import Recording, Session
    assert Session is Recording
    R = Recording(out_dir, tag='', raw=False)
    tr = R.traces()
    for c in ('t_s', 'frame_ok', 'global_zmip', 'population_dRR0', 'reversal'):
        assert c in tr.columns, c
    assert len(tr) == R.T == R.pp.shape[0]
    rev = R.reversals()
    assert rev.shape == (R.T,)
    assert R.rev_source in ('beh_reversal (preprocessed.zarr)', 'NIR reversal_mask', 'velocity < 0', 'none')
    assert tr.equals(R.traces())                      # cached copy


def test_projections_and_planes(out_dir):
    from g5ht_analysis.common.recording import Recording
    R = Recording(out_dir, tag='', raw=False, disk_cache=True)
    P = R.projections('dRR0_filtered')
    keys = {(s, m, a) for s in ('max', 'mean') for m in (True, False) for a in ('z', 'h', 'w')}
    assert keys <= set(P)
    assert P[('max', True, 'z')].shape == (R.T, R.H, R.W)
    assert P[('max', True, 'h')].shape == (R.T, R.Z, R.W)
    assert P[('argmax', True, 'z')].dtype == np.int8
    assert os.path.exists(os.path.join(R.cache_dir, 'proj_dRR0_filtered.npz'))
    R2 = Recording(out_dir, tag='', raw=False)
    P2 = R2.projections('dRR0_filtered')             # from the on-data cache
    assert np.allclose(np.nan_to_num(P2[('max', True, 'z')]), np.nan_to_num(P[('max', True, 'z')]), atol=1e-2)
    pl = R.plane('dRR0_filtered', 1)
    assert pl.shape == (R.T, R.H, R.W)
    assert R.rel_plane('gfp', 0).shape == (R.T, R.H, R.W)
    vt = R.voxel_traces(1, R.H // 2, R.W // 2)
    assert 'dRR0_filtered' in vt.columns and 'filled' in vt.columns
    tab = R.exclusion_table()
    assert 'VALID' in tab.reason.values


def test_walkthrough_helpers(out_dir):
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.viewers import walkthrough as wt
    from g5ht_analysis.viewers.widgets import fig_signal_velocity_scatter
    from g5ht_analysis.common.recording import Recording
    R = Recording(out_dir, tag='', raw=False)
    assert isinstance(wt.checks(R), list)
    tab = wt.exclusion_reasons(R)
    assert len(tab) > 0
    fig, order = wt.zmip_sorted(R, n=50)
    assert order.size == R.H * R.W
    tr = R.traces()
    if 'velocity' not in tr:
        tr['velocity'] = np.sin(np.arange(R.T) / 10.0)
    fig = fig_signal_velocity_scatter(tr)
    assert len(fig.axes) >= 3
