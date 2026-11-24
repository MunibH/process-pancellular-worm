"""caches (notebook 24): a step is ok / stale / missing by its files, and run() builds only what is needed."""
import os
import time

import numpy as np
import pytest

from g5ht_analysis.caches import steps as ST


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Two fake steps in a temporary folder: 'a' (per worm, from a source file) and 'b' (once, from every 'a')."""
    d = str(tmp_path)
    worms = ['w1', 'w2', 'w3']
    src = lambda w: os.path.join(d, f'{w}.src')                              # noqa: E731
    a = lambda w: os.path.join(d, f'{w}.a')                                  # noqa: E731
    built = []
    for w in worms:
        open(src(w), 'w').close()
        os.utime(src(w), (1000, 1000))

    def build_a(w, ctx):
        if w == 'w3':
            raise ValueError('broken worm')
        open(a(w), 'w').close()
        built.append(('a', w))

    def build_b(_, ctx):
        open(os.path.join(d, 'all.b'), 'w').close()
        built.append(('b', None))
    steps = [ST.Step('a', 'per worm', '15', lambda c: worms, lambda w, c: [a(w)], lambda w, c: [src(w)], build_a),
             ST.Step('b', 'once', '16', lambda c: [None], lambda _, c: [os.path.join(d, 'all.b')],
                     lambda _, c: [a(w) for w in worms], build_b),
             ST.Step('h', 'long', '17', lambda c: [('m', 2)], lambda it, c: [os.path.join(d, 'm_k2.h')], lambda it, c: [],
                     lambda it, c: built.append(('h', it)), heavy=True, slurm='g5ht-analysis slurm x --stage h')]
    monkeypatch.setattr(ST, 'STEPS', steps)
    monkeypatch.setattr(ST, 'BY_KEY', {s.key: s for s in steps})
    monkeypatch.setenv('SLURM_JOB_ID', '1')
    return ST.Ctx(log=lambda *_: None), built, src, a


def test_steps_are_missing_then_ok_then_stale_and_run_builds_only_what_is_needed(fake):
    ctx, built, src, a = fake
    st = ST.status(ctx)
    assert st.loc['a', 'missing'] == 3 and st.loc['b', 'missing'] == 1 and st.loc['h', 'kind'] == 'Slurm'
    res = ST.run('a', ctx)
    assert res['w1'].startswith('built') and res['w3'].startswith('FAILED: ValueError')   # one failure, the rest built
    assert list(ST.detail('a', ctx).state) == ['ok', 'ok', 'missing']
    ST.run('b', ctx)
    assert ST.status(ctx).loc['b', 'ok'] == 1
    built.clear()
    assert ST.run('a', ctx, items=['w1', 'w2']) == {'w1': 'ok', 'w2': 'ok'} and built == []   # up to date: nothing rebuilt
    ST.run('a', ctx, items=['w1'], force=True)
    assert built == [('a', 'w1')]
    # the source of w2 changes -> w2 is stale; rebuilding it makes the step made from all worms stale too
    now = time.time() + 50
    os.utime(src('w2'), (now, now))
    assert ST.detail('a', ctx).loc['w2', 'state'] == 'stale'
    later = now + 50
    built.clear()
    ST.run('a', ctx)
    os.utime(a('w2'), (later, later))
    assert ('a', 'w2') in built and ST.detail('a', ctx).loc['w2', 'state'] == 'ok'
    assert ST.detail('b', ctx).loc['all', 'state'] == 'stale'
    # a long step only runs when asked
    built.clear()
    assert ST.run('h', ctx) == {} and built == []
    ST.run('h', ctx, heavy=True)
    assert built == [('h', ('m', 2))]
    out = ST.run_all(ctx, keys=['a', 'b'])
    assert set(out) == {'a', 'b'}


def test_building_is_refused_on_a_login_node(fake, monkeypatch):
    ctx, built, *_ = fake
    monkeypatch.delenv('SLURM_JOB_ID')
    assert not ST.on_compute_node()
    with pytest.raises(RuntimeError, match='login node'):
        ST.run('a', ctx)
    assert built == [] and ST.status(ctx).loc['a', 'missing'] == 3              # the status tables still work
    ST.run('a', ctx, allow_login=True)
    assert ('a', 'w1') in built


def test_a_flow_cache_made_with_other_settings_counts_as_stale(tmp_path, monkeypatch):
    p = str(tmp_path / 'worm001_flow.npz')
    monkeypatch.setattr(ST, '_flow_path', lambda w: p)
    ctx = ST.Ctx()
    assert ST.flow_settings_differ('worm001', ctx) == {} and ST._s_flow('worm001', ctx) == 'missing'
    want = ctx.flow_cfg('worm001').flow_params()
    flat = {f'params.{k}': np.asarray(v) for k, v in want.items()}
    np.savez(p, **flat)
    assert ST.flow_settings_differ('worm001', ctx) == {} and ST._s_flow('worm001', ctx) is None
    other = ST.Ctx(flow_settings=dict(sigma_xy=2.0, denoise='none'))
    diff = ST.flow_settings_differ('worm001', other)
    assert 'sigma_xy' in diff and diff['denoise'] == ('rate', 'none') and ST._s_flow('worm001', other) == 'stale'


def test_behaviour_blocks_instead_of_failing(tmp_path, monkeypatch):
    """A worm whose recording has no behaviour is blocked (with the reason) in the behaviour steps, never built;
    with a raw NIR file it is 'missing' and submit_behaviour lists the jobs without submitting."""
    from g5ht_analysis.caches import steps as ST
    nd2 = {w: str(tmp_path / 'day' / f'date-20260101_strain-x_{w}.nd2') for w in ('wa', 'wb', 'wc')}
    monkeypatch.setattr(ST, '_nd2', lambda w: nd2[w])
    monkeypatch.setattr(ST.Ctx, 'names', lambda self: list(nd2))
    monkeypatch.setattr(ST, 'product_time', lambda *a, **k: None)
    monkeypatch.setattr(ST, '_cache', lambda study, *parts: str(tmp_path.joinpath('cache', study, *parts)))
    monkeypatch.setenv('SLURM_JOB_ID', '1')
    ds = lambda w, *parts: tmp_path.joinpath('day', f'date-20260101_strain-x_{w}', *parts)
    # wa: complete; wb: raw NIR file only; wc: nothing, but a look-alike with another date
    (ds('wa', 'nir')).mkdir(parents=True)
    for f in ('nir_rez.h5', 'sync_results.h5'):
        ds('wa', 'nir', f).write_text('x')
    ds('wa', 'preprocess', 'preprocessed.zarr', 'beh_velocity').mkdir(parents=True)
    (tmp_path / 'day' / 'date-20260101_strain-x_wb.h5').write_text('x')
    (tmp_path / 'day' / 'date-20260111_strain-x_wc.h5').write_text('x')
    built, log = [], []
    monkeypatch.setattr(ST, '_b_worms', lambda w, c: built.append(w))
    monkeypatch.setitem(ST.BY_KEY, 'worms', ST.dataclasses_replace(ST.BY_KEY['worms'], build=lambda w, c: built.append(w)))
    ctx = ST.Ctx(log=log.append)
    b = ST.behaviour(ctx)
    assert list(b['state']) == ['ok', 'missing', 'blocked']
    assert 'another date' in b.loc['wc', 'why'] and 'ln -s' in b.loc['wc', 'to do']
    d = ST.detail('worms', ctx)
    assert list(d['state']) == ['missing', 'blocked', 'blocked'] and 'no behaviour' in d.loc['wb', 'why']
    res = ST.run('worms', ctx)
    assert built == ['wa'] and res['wb'].startswith('blocked: no behaviour') and not any('FAILED' in v for v in res.values())
    sub = ST.submit_behaviour(ctx, dry_run=True)
    assert sub['wa'] == 'ok' and sub['wb'].startswith('would submit: nir -> preprocess') and sub['wc'].startswith('blocked')
    assert ST.run('beh', ctx)['wb'].startswith('missing')
