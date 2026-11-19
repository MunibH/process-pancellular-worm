"""apalign (notebook 22): the landmark map recovers a known piecewise stretch."""
import numpy as np
import pytest

from g5ht_analysis.apalign.mapping import ApMap, col_to_px, flip_dv, leave_one_out, px_to_col, warp_columns, warp_image

REF = {'nose': 40.0, 'mc': 230.0, 'grinder': 410.0, 'phx_int': 450.0}
TGT = {'nose': 25.0, 'mc': 180.0, 'grinder': 400.0, 'phx_int': 430.0}      # squeezed, then stretched, vs REF


def test_map_recovers_a_known_piecewise_stretch_and_keeps_invalid_columns_nan():
    m = ApMap(TGT, REF)
    assert np.allclose(m.to_ref(list(TGT.values())), list(REF.values()))
    x = np.linspace(-20, 520, 200)                                           # includes both extrapolated ends
    assert np.allclose(m.to_target(m.to_ref(x)), x)
    assert np.all(np.diff(m.to_ref(x)) > 0)
    # a signal defined on the reference anatomy, sampled on the target worm's columns ...
    f = lambda px_ref: np.sin(px_ref / 37.0) + 0.002 * px_ref               # noqa: E731
    cols = np.arange(166)
    K = np.tile(f(m.to_ref(col_to_px(cols))), (4, 1))
    valid = np.ones(166, bool)
    valid[:10] = False
    out = warp_columns(K, m, valid)
    ok = np.isfinite(out[0])
    # ... comes back as that signal on the reference columns (linear-interpolation error only)
    assert ok.sum() > 120 and np.abs(out[0][ok] - f(col_to_px(cols))[ok]).max() < 0.01
    src = px_to_col(m.to_target(col_to_px(cols)))                            # where each output column came from
    assert not ok[(src < 10) | (src > 165)].any()                            # invalid / off-grid input stays NaN


def test_bad_landmarks_are_rejected_and_leave_one_out_is_zero_for_a_uniform_stretch():
    with pytest.raises(ValueError):
        ApMap({**TGT, 'mc': 405.0}, REF)                                     # mc behind the grinder
    with pytest.raises(ValueError):
        ApMap({'nose': 25.0}, REF)                                           # one shared landmark
    uniform = {k: 0.9 * v + 5 for k, v in REF.items()}
    assert max(abs(e) for e in leave_one_out(uniform, REF).values()) < 1e-9
    assert abs(leave_one_out(TGT, REF)['mc']) > 1.0                          # a non-uniform worm is not predicted


def test_dv_flip_reverses_rows_only_for_flipped_worms_and_old_named_files_become_point_numbers():
    from g5ht_analysis.apalign.data import _ids, point_colors, sort_ids
    X = np.arange(2 * 4 * 166, dtype=float).reshape(2, 4, 166)               # (time, D-V, A-P)
    same = ApMap.identity(REF)
    assert np.array_equal(warp_image(X, same, native=False), X)
    assert np.array_equal(warp_image(X, ApMap.identity(REF, dv_flip=True), native=False), X[:, ::-1])
    assert np.array_equal(flip_dv(X, True, axis=1), X[:, ::-1]) and flip_dv(X, False) is X
    assert _ids({'nose': 40, 'phx_int': 450, 'bw_d': 9, '7': 480}) == {'1': 40.0, '6': 450.0, '7': 480.0}
    assert sort_ids(['10', '2', '1']) == ['1', '2', '10'] and len(set(point_colors(['1', '2', '10']).values())) == 3


# ----------------------------------------------------------------------------- point sets and the tool
def test_point_numbers_follow_the_reference_order_and_bounds_keep_that_order():
    from g5ht_analysis.apalign import mapping as M
    ref = {'1': 40.0, '2': 230.0, '9': 100.0}                               # id 9 was added later, between 1 and 2
    assert M.order(ref) == ['1', '9', '2'] and M.numbers(ref) == {'1': '1', '9': '2', '2': '3'}
    worm = {'1': 30.0, '2': 200.0, '7': 5.0}                                 # 7 is not a reference point: ignored
    assert M.renumber(worm, ref) == {'1': 30.0, '3': 200.0}
    assert M.bounds(worm, ref, '9') == (31.0, 199.0)                         # the missing point's allowed range
    assert M.in_order({'1': 30.0, '9': 90.0, '2': 200.0}, ref) and not M.in_order({'1': 30.0, '9': 250.0, '2': 200.0}, ref)
    s = M.spread({'1': -50.0, '9': -20.0, '2': 900.0}, ref)                  # an off-image guess becomes usable
    assert M.in_order(s, ref) and min(s.values()) >= 0 and max(s.values()) <= 499
    assert M.review({'1': 30.0, '2': 200.0}, ref, {'1': 40.0, '2': 215.0}) == \
        ['point 2 not placed', 'reference point 3 moved since this worm was saved']
    assert M.review({'1': 30.0, '9': 90.0, '2': 200.0}, ref, dict(ref)) == []


@pytest.fixture
def tool_env(tmp_path, monkeypatch):
    """The tool on three worms with fake anatomy and landmark files in a temporary folder."""
    import json
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.apalign import config as C, data as AD, tool as T
    rng = np.random.default_rng(0)

    def anatomy(worm, cfg=None):
        mip = rng.random((200, 500)).astype(np.float32)
        return {'mip': mip, 'profile': mip.mean(0), 'valid': np.ones(166, bool), 'edge_px': 40.0}
    monkeypatch.setattr(AD, 'load_anatomy', anatomy)
    cfg = C.Config().with_(load=dict(landmark_dir=str(tmp_path), worms=('worm001', 'worm002', 'worm003')),
                           map=dict(seed_from_pilot=False))
    # worm001 / worm002 as saved by the FIRST version of the tool (named landmarks, no D-V flip, no schema)
    names = ['nose', 'pc_mc', 'mc', 'isthmus', 'grinder', 'phx_int']
    for w, xs in (('worm001', [43, 210, 234, 329, 414, 446]), ('worm002', [38, 193, 218, 313, 389, 432])):
        with open(AD.landmark_path(w, cfg), 'w') as f:
            json.dump({'worm': w, 'landmarks_px': dict(zip(names, map(float, xs))), 'reference': 'worm001',
                       'reference_landmarks_px': dict(zip(names, [43.0, 210, 234, 329, 414, 446])) if w != 'worm001'
                       else None, 'note': 'old'}, f)
    return cfg, AD, T


def _mouse(tool, ax, um, button=1, to_um=None):
    """Press (and optionally drag to ``to_um``) and release at ``um`` in panel ``ax``."""
    from matplotlib.backend_bases import MouseEvent
    c = tool.fig.canvas
    c.draw()
    x, y = ax.transData.transform((um, 30))
    c.callbacks.process('button_press_event', MouseEvent('button_press_event', c, x, y, button=button))
    if to_um is not None:
        x, y = ax.transData.transform((to_um, 30))
        c.callbacks.process('motion_notify_event', MouseEvent('motion_notify_event', c, x, y, button=button))
    c.callbacks.process('button_release_event', MouseEvent('button_release_event', c, x, y, button=button))


def test_adding_a_reference_point_renumbers_everything_and_old_files_stay_valid(tool_env):
    cfg, AD, T = tool_env
    tool = T.ApAlignTool(cfg, worm='worm002')
    assert [tool.num[i] for i in tool.ids] == ['1', '2', '3', '4', '5', '6'] and tool.reasons('worm002') == []
    tool.add_tb.value = True
    _mouse(tool, tool.ax_ref, 100 * 0.36)                                    # new point between points 1 and 2
    assert not tool.add_tb.value and tool.last_error == ''
    assert [round(tool.ref_pts[i]) for i in tool.ids] == [43, 100, 210, 234, 329, 414, 446]
    new = tool.sel
    assert tool.num[new] == '2' and tool.num['2'] == '3' and tool.num['6'] == '7'   # the old points moved up
    assert 'point 2 not placed' in tool.reasons('worm002')[0]
    lo, hi = 38 + 1, 193 - 1
    _mouse(tool, tool.ax_tgt, 300 * 0.36)                                    # outside its neighbours: refused
    assert new not in tool.lm['worm002'] and 'must lie' in tool.msg.value
    _mouse(tool, tool.ax_tgt, 95 * 0.36)                                     # inside: placed
    assert abs(tool.lm['worm002'][new] - 95) < 1 and lo < tool.lm['worm002'][new] < hi
    assert tool.save() is not None and tool.dirty == set() and tool.reasons('worm002') == []
    # on disk: maps and figures see numbers in A-P order; the untouched old worm file still loads
    assert list(AD.load_landmarks('worm001', cfg)) == ['1', '2', '3', '4', '5', '6', '7']
    m = AD.load_map('worm002', cfg)
    assert len(m.names) == 7 and abs(float(m.to_ref(95.0)) - 100.0) < 1.5
    st = AD.status(cfg)
    assert st.loc['worm002', 'points'] == '7/7' and st.loc['worm002', 'review'] == ''


def test_drags_stop_at_neighbours_undo_restores_and_reference_deletion_asks_twice(tool_env):
    cfg, AD, T = tool_env
    tool = T.ApAlignTool(cfg, worm='worm002')
    _mouse(tool, tool.ax_tgt, 218 * 0.36, to_um=400 * 0.36)                  # drag point 3 far past point 4
    assert 312 - 1e-6 <= tool.lm['worm002']['3'] <= 312 + 1e-6 and tool.current_map()[0] is not None
    tool.undo()
    assert tool.lm['worm002']['3'] == 218.0 and 'worm002' not in tool.dirty
    tool.redo()
    assert tool.lm['worm002']['3'] == 312.0
    tool.undo()
    _mouse(tool, tool.ax_ref, 234 * 0.36, to_um=300 * 0.36)                  # reference locked: nothing moves
    assert tool.ref_pts['3'] == 234.0 and 'locked' in tool.msg.value
    tool.edit_ref.value = True
    _mouse(tool, tool.ax_ref, 234 * 0.36, button=3)                          # first right-click only arms
    assert '3' in tool.ref_pts and 'again' in tool.msg.value
    _mouse(tool, tool.ax_ref, 234 * 0.36, button=3)                          # second deletes for every worm
    assert '3' not in tool.ref_pts and len(tool.ids) == 5 and '3' not in tool.pts('worm002')
    assert len(tool.current_map()[0].names) == 5
    tool.undo()
    assert '3' in tool.ref_pts and tool.lm['worm002']['3'] == 218.0
    tool.set(3, px=240.0, worm='worm001')                                    # the reference point moved ...
    tool.save_reference()
    assert 'reference point 3 moved' in '; '.join(tool.reasons('worm002'))   # ... so the saved worm is flagged
    assert 'reference point 3 moved' in AD.status(cfg).loc['worm002', 'review']
    tool.save()                                                              # looked at and saved again: cleared
    assert tool.reasons('worm002') == [] and AD.status(cfg).loc['worm002', 'review'] == ''


def test_unlabelled_worm_starts_from_a_guess_that_is_never_saved_silently_and_flip_round_trips(tool_env):
    cfg, AD, T = tool_env
    tool = T.ApAlignTool(cfg)
    assert tool.worm == 'worm003' and 'worm003' in tool.guessed and tool.current_map()[0] is not None
    assert tool.save_all() == [] and not AD.is_labelled('worm003', cfg)      # a guess is not saved by "save all"
    tool.flip_tb.value = True
    tool.set(2, um=70.0)
    assert tool.save() is not None and AD.load_dv_flip('worm003', cfg) and AD.load_map('worm003', cfg).dv_flip
    tool2 = T.ApAlignTool(cfg, worm='worm003')                               # a new session reads it all back
    assert tool2.flip_tb.value and abs(tool2.lm['worm003']['2'] * 0.36 - 70.0) < 1e-6 and tool2.todo() == []
    with open(AD.landmark_path('worm002', cfg), 'w') as f:                   # a damaged file is reported, not fatal
        f.write('{ not json')
    tool3 = T.ApAlignTool(cfg, worm='worm003')
    assert 'worm002' in tool3._problems and 'not a readable landmark file' in AD.status(cfg).loc['worm002', 'review']
