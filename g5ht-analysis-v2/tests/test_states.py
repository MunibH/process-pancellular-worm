"""Tests for g5ht_analysis.reversals.states (seconds).    uv run --no-sync python -m pytest tests/test_states.py"""
from __future__ import annotations

import numpy as np

from g5ht_analysis.reversals import states as ss


def _vel(dt=0.5):
    # forward 20 s, reverse 10 s with a 1-frame dip to 0, forward 20 s, pause 10 s, reverse 5 s
    segs = [(20, 0.02), (10, -0.02), (20, 0.02), (10, 0.0), (5, -0.02)]
    v = np.concatenate([np.full(int(d / dt), val) for d, val in segs])
    v[int(25 / dt)] = 0.0                       # a one-frame dip inside the reversal
    v[int(23 / dt)] = 0.004                     # a brief sub-threshold frame
    return v


def test_persistence_and_stitching():
    dt = 0.5
    v = _vel(dt)
    s = ss.label_states(v, dt)
    B = ss.bouts(s, dt, v)
    assert list(B.state) == [1, -1, 1, 0, -1], list(B.state)
    assert abs(B.duration_s.iloc[1] - 10.0) < 1.1                  # the dips did not break the reversal
    assert abs(B.duration_s.iloc[3] - 10.0) < 1.1 and B.name.iloc[3] == 'pause'


def test_onset_hazard():
    dt = 0.5
    s = ss.label_states(_vel(dt), dt)
    y = ss.onset_within(s, -1, dt, 10.0)
    on = np.flatnonzero(np.diff(np.r_[99, s]) != 0)
    first_rev = [o for o in on if s[o] == -1][0]
    assert y[first_rev - 1] == 1 and y[first_rev - int(9 / dt)] == 1 and y[first_rev - int(12 / dt)] == 0
    assert np.isnan(y[first_rev + 2])                               # already reversing


def test_noise_does_not_create_bouts():
    rng = np.random.default_rng(0)
    dt = 0.5
    v = 0.02 + rng.normal(scale=0.0015, size=400)
    s = ss.label_states(v, dt)
    assert np.all(s[np.isfinite(s)] == 1)
    v2 = rng.normal(scale=0.0015, size=400)                         # quiet worm
    s2 = ss.label_states(v2, dt)
    assert np.all(s2[np.isfinite(s2)] == 0)


def test_occupancy_table():
    import pandas as pd
    dt = 0.5
    v = _vel(dt)
    T = pd.DataFrame({'t': np.arange(v.size) * dt, 'velocity': v, 'state': np.sign(v)})
    ss.add_state_columns(T, v, dt)
    tab = ss.occupancy_table({'w': dict(T=T, dt=dt, group='g5ht')})
    assert tab.loc['w', 'reverse bouts'] == 2 and abs(tab.loc['w', 'time reverse'] - 15 / 65) < 0.05
