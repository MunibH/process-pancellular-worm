"""Pumping rate from hand-labelled onsets: counted in a centred window on any clock."""
import numpy as np
import pandas as pd

from g5ht_processing.nir.aggregate import load_pump_onsets, pumping_rate_at


def _onsets():
    # 2 Hz for 10 s, a 10 s pause, then 1 Hz for 10 s
    return np.r_[np.arange(0.0, 10.0, 0.5), np.arange(20.0, 30.01, 1.0)]


def test_rate_blocks_and_pause():
    on = _onsets()
    t = np.arange(0.0, 30.01, 0.05)
    r = pumping_rate_at(on, t, window_s=2.0)
    assert np.allclose(r[(t > 2) & (t < 8)], 2.0)
    assert np.all(r[(t > 12) & (t < 18)] == 0.0)          # a pause is 0, not interpolated
    assert np.allclose(r[(t > 22) & (t < 28)], 1.0)


def test_nan_outside_annotation_and_nan_times():
    on = _onsets()
    r = pumping_rate_at(on, np.array([-1.0, np.nan, 5.0, 31.0]))
    assert np.isnan(r[0]) and np.isnan(r[1]) and np.isnan(r[3]) and np.isfinite(r[2])
    assert np.all(np.isnan(pumping_rate_at(np.array([1.0]), np.array([1.0]))))


def test_load_pump_onsets_ms_to_s(tmp_path):
    f = tmp_path / "pumps.csv"
    pd.DataFrame({"pumps.ordinal": [0, 1, 2], "pumps.onset": [2615, 1317, 4000], "pumps.offset": 0}).to_csv(f, index=False)
    assert np.allclose(load_pump_onsets(f), [1.317, 2.615, 4.0])
