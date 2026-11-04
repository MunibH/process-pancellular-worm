"""Parity of the reversals helpers that moved to ``common`` against the old g5ht-analysis implementations
(the old modules are imported straight from ../g5ht-analysis/notebooks when that checkout exists)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

OLD = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'g5ht-analysis', 'notebooks')


@pytest.fixture(scope='module')
def old():
    if not os.path.isdir(OLD):
        pytest.skip('old g5ht-analysis checkout not present')
    sys.path.insert(0, OLD)
    import importlib
    import states, rev_glm  # noqa: E401
    return importlib.reload(states), importlib.reload(rev_glm)


def _tracks(n=600, dt=0.525, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros(n)
    t = 0
    while t < n:
        L = int(rng.integers(3, 60))
        v[t:t + L] = rng.choice([0.02, -0.02, 0.0, 0.004, -0.0025]) + rng.normal(0, 0.0015, min(L, n - t))
        t += L
    v[rng.integers(0, n, 15)] = np.nan
    return v, dt


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_label_states_bouts_onset(old, seed):
    from g5ht_analysis.reversals import states as new
    ss, _ = old
    v, dt = _tracks(seed=seed)
    s_old, s_new = ss.label_states(v, dt), new.label_states(v, dt)
    np.testing.assert_array_equal(np.isnan(s_old), np.isnan(s_new))
    np.testing.assert_array_equal(s_old[np.isfinite(s_old)], s_new[np.isfinite(s_new)])
    assert ss.bouts(s_old, dt, v).equals(new.bouts(s_new, dt, v))
    for k in (-1, 1):
        np.testing.assert_array_equal(ss.onset_within(s_old, k, dt), new.onset_within(s_new, k, dt))


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_label_reverse_states3_stitched(old, seed):
    from g5ht_analysis.reversals import rev_glm as new
    _, rg = old
    v, dt = _tracks(seed=seed)
    np.testing.assert_array_equal(rg.label_reverse(v, dt), new.label_reverse(v, dt))
    np.testing.assert_array_equal(rg.label_states3(v, dt), new.label_states3(v, dt))
    cond = np.isfinite(v) & (v < -0.002)
    np.testing.assert_array_equal(rg.stitched_mask(cond, dt), new.stitched_mask(cond, dt))
    assert rg.bout_table(rg.label_reverse(v, dt), dt).equals(new.bout_table(new.label_reverse(v, dt), dt))


def test_auc_and_pseudo_r2(old):
    from g5ht_analysis.common import stats
    _, rg = old
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.3).astype(float); p = np.clip(0.3 * y + rng.random(300) * 0.7, 0, 1)
    y[:5] = np.nan
    assert np.isclose(rg.auc(y, p), stats.auc(y, p))
    assert np.isclose(rg._pseudo_r2(y, p, 0.3), stats.pseudo_r2(y, p, 0.3))


def test_events_wrappers_delegate():
    """The study-level names are thin wrappers over common.events."""
    from g5ht_analysis.common import events as ev
    from g5ht_analysis.reversals import rev_glm, states
    v, dt = _tracks()
    np.testing.assert_array_equal(states.label_states(v, dt), ev.hysteresis_states(v, dt))
    np.testing.assert_array_equal(rev_glm.label_reverse(v, dt), ev.merged_reverse(v, dt))
    assert states.V_ON == ev.V_ON and rev_glm.V_NEG == ev.V_NEG
