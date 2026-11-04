"""Tests for notebooks/states.py (seconds).    uv run --no-sync python tests/test_states.py"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'notebooks'))

import states as ss  # noqa: E402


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


if __name__ == '__main__':
    failed = 0
    for k, fn in sorted(globals().items()):
        if k.startswith('test_') and callable(fn):
            try:
                fn(); print(f'PASS {k}')
            except Exception as e:  # noqa: BLE001
                failed += 1; print(f'FAIL {k}: {type(e).__name__}: {e}')
    sys.exit(1 if failed else 0)
