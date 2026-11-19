"""global1d rise / fall detection on synthetic traces with known turning points."""
import numpy as np
import pandas as pd

from g5ht_analysis.global1d import excursions as X
from g5ht_analysis.global1d.config import Config, DetectCfg, MetricsCfg

DT = 0.525


def _staircase(seed=0, noise=0.02):
    """Alternating exponential rises / falls of known timing: falls with τ = 6 s, rises linear."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 600, DT)
    y = np.zeros_like(t)
    turns = [(50, 1), (110, -1), (170, 1), (230, -1), (300, 1), (360, -1), (420, 1), (480, -1), (540, 1)]
    level, cur_t = 0.0, 0.0
    segs = []
    for (tt, d) in turns:
        segs.append((cur_t, tt, level, d))
        cur_t = tt
    for i, (a, b, _, d) in enumerate(segs):
        m = (t >= a) & (t < b)
        x = t[m] - a
        if d > 0:             # the segment before a peak is a rise (linear to +1)
            y[m] = x / (b - a)
        else:                 # falls: exponential from 1 towards 0
            y[m] = np.exp(-x / 6.0)
    y[t >= turns[-1][0]] = np.exp(-(t[t >= turns[-1][0]] - turns[-1][0]) / 6.0)
    return t, y + rng.normal(0, noise, t.size), turns


def test_zigzag_alternates_and_finds_every_turn():
    t, y, turns = _staircase()
    det = X.detect(y, DT, DetectCfg(method='zigzag', smooth_s=4.0, prominence=0.4, prom_mode='abs'), t=t)
    E = det['extrema']
    types = E.type.to_numpy()
    assert all(types[i] != types[i + 1] for i in range(len(types) - 1)), 'zigzag extrema must alternate'
    peaks = E[E.type == 'peak'].t.to_numpy()
    for tp, d in turns:
        if d > 0:                                  # every peak at the end of a rise is found within 3 s
            assert np.min(np.abs(peaks - tp)) < 3.0, tp
    ev = det['events']
    assert (ev.amp >= 0.4 - 1e-9).all()
    assert set(ev.kind) == {'rise', 'fall'}


def test_find_peaks_drops_unpaired_extrema():
    s = np.r_[np.linspace(0, 1, 40), np.linspace(1, 0.7, 10), np.linspace(0.7, 1.2, 10), np.linspace(1.2, 0, 40)]
    det = X.detect(s, 1.0, DetectCfg(method='find_peaks', smoother='none', prominence=0.2, prom_mode='abs', min_sep_s=1))
    det_z = X.detect(s, 1.0, DetectCfg(method='zigzag', smoother='none', prominence=0.2, prom_mode='abs'))
    assert len(det['events']) < len(det_z['events'])   # legacy pairing loses the stretches next to an edge
    assert len(det_z['events']) >= 3                # rise, small fall, rise, big fall
    assert (det_z['events'].kind == 'fall').sum() == 2


def test_metrics_recover_tau_and_durations():
    t, y, turns = _staircase(noise=0.005)
    det = X.detect(y, DT, DetectCfg(method='zigzag', smooth_s=3.0, prominence=0.5, prom_mode='abs'), t=t)
    D = pd.DataFrame({'t': t, 'state': np.zeros_like(t), 'vel_lp': np.zeros_like(t), 'rev': np.zeros_like(t)})
    ev = X.measure(det, D, MetricsCfg(fit_on='raw'))
    falls = X.kept(ev[ev.kind == 'fall'], MetricsCfg(exclude_short=False))
    assert len(falls) >= 3
    assert np.allclose(falls.tau.median(), 6.0, rtol=0.35), falls.tau.tolist()
    rises = X.kept(ev[ev.kind == 'rise'], MetricsCfg(exclude_short=False))
    assert np.allclose(rises['shape'].median(), 0.5, atol=0.1)          # linear rises: half done at half time
    assert (falls['shape'] < 0.35).all()                                   # exponential falls are front-loaded


def test_derivative_and_config_overrides():
    t, y, _ = _staircase()
    cfg = Config().with_(detect=dict(method='derivative', smooth_s=4.0, slope_thr=0.02, prom_mode='abs', prominence=0.4))
    det = X.detect(y, DT, cfg.detect, t=t)
    assert (det['events'].kind == 'fall').sum() >= 4
    try:
        Config().with_(detect=dict(nonsense=1))
    except KeyError:
        pass
    else:
        raise AssertionError('unknown field accepted')
