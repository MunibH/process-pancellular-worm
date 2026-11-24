"""nralign (notebook 23): the ring map recovers a known donut-to-donut deformation, and the tool keeps rings valid."""
from types import SimpleNamespace

import numpy as np
import pytest

from g5ht_analysis.nralign import ring as R
from g5ht_analysis.nralign.ring import Ring, RingMap

REF = Ring(20.0, 36.0, [6, 7, 5, 6], [14, 16, 12, 15])
TGT = Ring(24.0, 30.0, [5, 5, 6, 4], [11, 13, 15, 10])        # another centre, another egg shape


def _pattern(theta, rho):
    """A signal defined on ring coordinates: a bump in the ring, stronger on one side."""
    return (1.0 + 0.6 * np.cos(theta - 1.0)) * np.exp(-((rho - 1.5) / 0.5) ** 2)


def test_ring_coordinates_round_trip_and_the_map_sends_handles_onto_the_reference_handles():
    circle = Ring(20, 36, [6] * 4, [14] * 4)
    th = np.linspace(0, 2 * np.pi, 50)
    assert np.allclose(circle.radius(th, 'in'), 6) and np.allclose(circle.radius(th, 'out'), 14)
    rng = np.random.default_rng(0)
    ml, dv = rng.uniform(0, 42, 400), rng.uniform(0, 72, 400)
    assert np.allclose(TGT.from_polar(*TGT.to_polar(ml, dv)), (ml, dv))
    m = RingMap(TGT, REF)
    assert np.allclose(m.to_target(*m.to_ref(ml, dv)), (ml, dv))
    for h in R.HANDLES:                                                      # centre + the 8 edge handles coincide
        assert np.allclose(m.to_ref(*TGT.handle_xy(h)), REF.handle_xy(h))
    th_, rho = TGT.to_polar(*TGT.handle_xy('out_top'))
    assert np.isclose(rho, 2) and np.isclose(TGT.to_polar(*TGT.handle_xy('in_left'))[1], 1)
    assert TGT.flipped().flipped() == TGT and np.isclose(TGT.flipped().c_dv, R.DV_MAX - TGT.c_dv)
    assert TGT.flipped().r('in_top') == TGT.r('in_bottom')
    rc = TGT.recentred()                                                     # centre moves, no handle does ...
    assert rc.r('in_left') == rc.r('in_right') and rc.r('in_top') == rc.r('in_bottom')
    assert np.allclose(rc.handle_xy('out_left'), (TGT.handle_xy('out_left')[0], rc.c_dv))


def test_handles_stop_at_their_limits_and_leave_one_out_is_zero_for_a_uniformly_scaled_ring():
    r = REF.moved('in_right', 99.0, 0.0)                                     # dragged far past the outer edge
    assert r.r('in_right') == REF.r('out_right') - R.MIN_GAP
    assert REF.moved('out_top', 0.0, 99.0).r('out_top') == REF.r('in_top') + R.MIN_GAP
    assert REF.moved('in_top', 99.0, REF.c_dv - 3.0).r('in_top') == 3.0      # only its own axis counts
    far = REF.moved('out_left', -500.0, 0.0)                                 # may leave the image, by MARGIN at most
    assert far.c_ml - far.r('out_left') == -R.MARGIN
    assert REF.moved('centre', -5, 500) .c_ml == 0 and REF.moved('centre', -5, 500).c_dv == R.DV_MAX
    assert not REF.problems() and Ring(1, 1, [6] * 4, [6.5] * 4).problems()
    with pytest.raises(ValueError):
        RingMap(Ring(1, 1, [6] * 4, [5] * 4), REF)
    scaled = Ring(9, 9, [0.8 * v for v in REF.r_in], [1.3 * v for v in REF.r_out])
    assert max(abs(v) for v in R.leave_one_out(scaled, REF).values()) < 1e-9
    assert abs(R.leave_one_out(TGT, REF)['in_top']) > 0.5


@pytest.mark.parametrize('flip', [False, True])
def test_a_pattern_tied_to_the_ring_lands_on_the_reference_ring_after_warping(flip):
    # the worm's raw section: the pattern on ITS ring (stored D-V-reversed when the worm is flipped)
    th, rho = R.ring_coords(TGT, flip)
    raw = _pattern(th, rho)
    raw[:3] = np.nan                                                         # 3 M-L slices without valid voxels
    X = np.stack([raw, 2 * raw])                                             # (time, M-L, D-V)
    m = RingMap(TGT, REF, 'w', 'ref', dv_flip=flip)
    out = R.warp_section(X, m)
    want = _pattern(*R.ring_coords(REF))                                     # the same pattern on the reference ring
    ok = np.isfinite(out[0])
    assert ok.sum() > 800 and np.abs(out[0][ok] - want[ok]).max() < 0.08    # bilinear error only
    assert np.allclose(out[1][ok], 2 * out[0][ok])
    ML, DV = R.grid()
    src_ml = m.to_target(ML, DV)[0]
    assert not ok[src_ml < 2 * R.ML_UM].any()                                # invalid / off-grid input stays NaN
    U = R.unroll(raw, TGT, flip)                                             # (theta, rho): no reference needed
    tg, rg = R.polar_grid()
    good = np.isfinite(U)
    assert good.sum() > 400 and np.abs(U - _pattern(tg[:, None], rg[None]))[good].max() < 0.08
    z = R.zone_means(raw, TGT, flip)
    assert z.shape == (3,) and z[1] > 3 * z[0] and z[1] > 3 * z[2]           # the bump sits in the ring zone


# ----------------------------------------------------------------------------- files, tool, pipeline
def _volume(ring_aligned, flip, shift_px=0):
    """Fake anatomy with a bright donut on the worm's ring, in a band around native px 300 + shift."""
    th, rho = R.ring_coords(ring_aligned, flip, R.N_ML, R.N_DV, R.ML_UM, R.DV_UM)
    donut = np.exp(-((rho - 1.5) / 0.4) ** 2).astype(np.float32)
    rfp = np.zeros((R.N_ML, R.N_DV, 500), np.float32)
    rfp[:, :, 280 + shift_px:340 + shift_px] = donut[:, :, None]
    return {'rfp': rfp, 'gfp': rfp[:, 1::3, 1::3][:, :66, :166].copy()}


RINGS = {'worm001': (REF, False), 'worm002': (TGT, True), 'worm003': (Ring(18, 40, [7] * 4, [13] * 4), False)}
SHIFT = {'worm001': 0, 'worm002': -30, 'worm003': 0}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Three worms in a temporary folder: fake volumes, notebook-22 files for worm001 / worm002 (worm002 is D-V
    flipped and sits 30 px more anterior), none for worm003."""
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.apalign import data as AD
    from g5ht_analysis.nralign import config as C, data as ND, tool as T
    cfg = C.Config().with_(load=dict(landmark_dir=str(tmp_path), ap_landmark_dir=str(tmp_path), cache_dir=str(tmp_path),
                                     worms=tuple(RINGS)), signal=dict(exclude=(), min_worms=1))
    ref_pts = {'1': 40.0, '2': 250.0, '3': 450.0}
    AD.save_landmarks('worm001', ref_pts, cfg.ap_cfg())
    AD.save_landmarks('worm002', {k: v - 30 for k, v in ref_pts.items()}, cfg.ap_cfg(), reference_landmarks=ref_pts,
                      dv_flip=True)
    monkeypatch.setattr(ND, 'load_volume', lambda w, cfg=None: _volume(*RINGS[w], SHIFT[w]))
    return cfg, ND, T


def _mouse(tool, ax, xy, to=None):
    from matplotlib.backend_bases import MouseEvent
    c = tool.fig.canvas
    c.draw()
    x, y = ax.transData.transform(xy)
    c.callbacks.process('button_press_event', MouseEvent('button_press_event', c, x, y, button=1))
    if to is not None:
        x, y = ax.transData.transform(to)
        c.callbacks.process('motion_notify_event', MouseEvent('motion_notify_event', c, x, y, button=1))
    c.callbacks.process('button_release_event', MouseEvent('button_release_event', c, x, y, button=1))


def test_tool_band_follows_the_ap_map_rings_are_clamped_undone_and_saved_in_the_raw_frame(env):
    cfg, ND, T = env
    tool = T.NrAlignTool(cfg, worm='worm002')
    assert tool.edit_ref.value and tool.last_error == ''                     # nothing saved: reference is editable
    assert tool.band_of('worm001') == (290.0, 330.0) and tool.mode['worm002'] == 'predicted'
    assert np.allclose(tool.band_of('worm002'), (260.0, 300.0))              # through the A-P map (30 px anterior)
    assert tool.guessed == {'worm001', 'worm002'}
    g = tool.ring['worm002']                                                 # guess: on the tissue, displayed frame
    assert abs(g.c_ml - TGT.c_ml) < 3 and abs(g.c_dv - TGT.c_dv) < 3      # (an egg's centroid is near, not at, its centre)
    assert tool.save() is None and 'starting guess' in tool.msg.value        # the reference is not fitted yet
    # fit the reference with the mouse: drag its band line and two handles
    _mouse(tool, tool.ax_br, (290 * 0.36, 30), (285 * 0.36, 30))
    assert tool.band_of('worm001')[0] == pytest.approx(285, abs=0.6)
    assert tool.band_of('worm002')[0] == pytest.approx(255, abs=0.6)         # the target's band followed
    r = tool.ring['worm001']
    _mouse(tool, tool.ax_sr, r.handle_xy('in_right'), (r.c_ml + 30, r.c_dv)) # past the outer edge: stops there
    assert tool.ring['worm001'].r('in_right') == r.r('out_right') - R.MIN_GAP
    tool.undo()
    assert tool.ring['worm001'] == r and 'worm001' in tool.guessed
    tool.set_ring(REF, worm='worm001')
    assert tool.save_reference() is not None and 'worm001' not in tool.dirty
    # the target: a click without movement changes nothing; then fit, save
    n = len(tool._undo)
    _mouse(tool, tool.ax_st, tool.ring['worm002'].handle_xy('centre'))
    assert len(tool._undo) == n and 'worm002' in tool.guessed
    _mouse(tool, tool.ax_bt, (tool.band_of('worm002')[1] * 0.36, 30), (310 * 0.36, 30))
    assert tool.mode['worm002'] == 'manual' and tool.band_of('worm002')[1] == pytest.approx(310, abs=0.6)
    tool.follow_map()
    assert tool.mode['worm002'] == 'predicted'
    tool.set_ring(TGT)
    assert tool.save() is not None and tool.reasons('worm002') == [] and tool.dirty == set()
    rec = ND.load_record('worm002', cfg)                                     # on disk: RAW frame (worm is flipped)
    assert rec['ring'] == TGT.flipped() and rec['band_mode'] == 'predicted' and not rec['ring_guess']
    m = ND.load_map('worm002', cfg)
    assert m.dv_flip and m.target == TGT and m.reference == REF
    # moving the reference band afterwards flags the saved worm; undo clears the flag
    tool.set_band(270, 330, worm='worm001')
    assert any('band' in s for s in tool.reasons('worm002')) and 'worm002' in tool.todo()
    tool.undo()
    assert tool.reasons('worm002') == []
    # a worm without an A-P map copies the reference band and says so; an untouched guess is saved as a guess
    tool.select('worm003')
    assert tool.band_of('worm003') == tool.band_of('worm001') and 'no A-P map' in tool.info.value
    assert tool.save() is not None
    assert ND.load_record('worm003', cfg)['ring_guess'] and ND.load_map('worm003', cfg) is None
    assert 'starting guess' in ND.status(cfg).loc['worm003', 'review']
    tool.accept()
    tool.save()
    assert ND.load_map('worm003', cfg) is not None and ND.status(cfg).loc['worm003', 'review'] == ''
    # a damaged file is reported, not fatal
    with open(ND.landmark_path('worm003', cfg), 'w') as f:
        f.write('{"ring": {"c_ml": 1}')
    t2 = T.NrAlignTool(cfg, worm='worm002')
    assert 'worm003' in t2._problems and t2.last_error == ''
    assert tool.last_error == ''


def test_extract_and_stack_put_a_ring_bound_signal_on_the_reference_ring(env, monkeypatch):
    cfg, ND, T = env
    rng = np.random.default_rng(1)
    for w, (ring, flip) in RINGS.items():
        ND.save_record(w, cfg, (290 + SHIFT[w], 330 + SHIFT[w]), 'manual', ring=ring.aligned(flip))

    def fake_pp(worm):
        ring, flip = RINGS[worm]
        sec = _pattern(*R.ring_coords(ring, flip)).astype(np.float32)        # (39, 66), raw frame
        T_ = 40
        amp = np.where(np.arange(T_) >= 20, 2.0, 1.0).astype(np.float32)     # doubles at the encounter
        cols = ND.band_cols((290 + SHIFT[worm], 330 + SHIFT[worm]))
        arr = rng.normal(0, 5, (T_, 39, 66, 166)).astype(np.float32)         # elsewhere: noise that must not leak in
        arr[:, :, :, cols] = amp[:, None, None, None] * sec[None, :, :, None]
        vm = np.ones((39, 66, 166), bool)
        vm[:2] = False
        ok = np.ones(T_, bool)
        ok[5] = False
        return SimpleNamespace(array=lambda name: arr, valid_mask=vm, t_s=np.arange(T_) * 0.5, frame_ok=ok,
                               encounter_frame=20)
    monkeypatch.setattr(ND, '_pp', fake_pp)
    assert ND.cache_state('worm002', cfg) == 'missing'
    for w in RINGS:
        assert ND.extract(w, cfg, verbose=False) is not None
    assert ND.extract('worm001', cfg, verbose=False) is None and ND.cache_state('worm002', cfg) == 'ok'
    cfg = cfg.with_(signal=dict(t_before_s=8.0, t_after_s=8.0, pre_s=(-8.0, 0.0), post_s=(0.0, 8.0)))
    S = ND.stack(cfg, verbose=False)
    assert S['names'] == list(RINGS) and S['before'].shape[2:] == (39, 66)
    from g5ht_analysis.nralign import figures as F
    M = F.window_maps(S, cfg)
    want = _pattern(*R.ring_coords(REF))                                     # pre amplitude 1, post 2 -> diff = 1
    for k in range(3):
        d = M['diff']['after'][k]
        ok = np.isfinite(d)
        assert ok.sum() > 500 and np.abs(d[ok] - want[ok]).max() < 0.1
    c = F.similarity_table({'names': []}, S, cfg)
    assert (c.after > 0.98).all() and (c.before < 0.9).all()                 # alike only after alignment
    assert np.nanmax(np.abs(S['zones'][:, :, 1] / S['zones'][0:1, :, 1] - 1)) < 0.25   # ring zone alike without warp
    # moving a worm's band makes its cache stale, and stale caches are not used
    ND.save_record('worm003', cfg, (200, 240), 'manual', ring=RINGS['worm003'][0])
    assert ND.cache_state('worm003', cfg) == 'stale' and 'worm003' not in ND.stack(cfg, verbose=False)['names']
