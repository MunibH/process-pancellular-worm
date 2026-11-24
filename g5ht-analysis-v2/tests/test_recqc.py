"""recqc (notebook 25): the saved "usable" decision, the automatic checks and the decision tool."""
import json
import os

import numpy as np
import pytest

from g5ht_analysis.common import usable as U

FP = {'preprocessed_at': '2026-11-12T10:00:00', 'schema': '2.2', 'n_volumes': 600, 'encounter_volume': 150, 'nir_format': 2}


# ----------------------------------------------------------------------------- the decision file
def test_decision_round_trip_staleness_and_what_ok_means(tmp_path, monkeypatch):
    nd2 = '/data/x/date-1_worm001.nd2'
    root = str(tmp_path)
    monkeypatch.setattr(U, 'fingerprint', lambda *a, **k: dict(FP))
    d = U.load(nd2, root)
    assert not d.reviewed and d.state == 'undecided' and d.ok() and not d.ok(include_unreviewed=False)
    p = U.save(nd2, 'usable', {'signal': True, 'locomotion': False, 'posture_nose': True, 'pumping': False, 'encounter': True},
               t_range_s=(0, 420), reasons=['tracking lost'], note='late drift', root=root)
    d = U.load(nd2, root)
    assert d.verdict == 'usable' and d.t_range_s == (0.0, 420.0) and d.reasons == ('tracking lost',) and not d.stale
    assert d.ok() and d.ok('signal') and not d.ok('locomotion') and d.ok(include_unreviewed=False)
    with pytest.raises(KeyError):
        d.ok('speed')
    # the product is preprocessed again and the encounter moves: the decision is kept but flagged
    monkeypatch.setattr(U, 'fingerprint', lambda *a, **k: {**FP, 'preprocessed_at': '2026-12-01T09:00:00', 'encounter_volume': 160})
    d = U.load(nd2, root)
    assert d.stale and set(d.changed) == {'preprocessed_at', 'encounter_volume'} and d.state == 'usable (stale)'
    # saving again keeps the previous file; not usable / unsure
    U.save(nd2, 'not_usable', reasons=['too short'], root=root)
    assert os.path.exists(p + '.bak') and not U.load(nd2, root).ok() and not U.load(nd2, root).ok('signal')
    U.save(nd2, 'unsure', note='?', root=root)
    assert U.load(nd2, root).ok() and not U.load(nd2, root).ok(include_unreviewed=False)
    with pytest.raises(ValueError):
        U.save(nd2, 'maybe', root=root)
    with pytest.raises(ValueError):
        U.save(nd2, 'usable', t_range_s=(100, 50), root=root)
    with pytest.raises(KeyError):
        U.save(nd2, 'usable', {'speed': True}, root=root)
    with open(p, 'w') as f:                                                  # a damaged file is reported, not raised
        f.write('{"verdict": ')
    d = U.load(nd2, root)
    assert d.error and not d.reviewed
    assert U.table([nd2], root).iloc[0].decision == 'unreadable file'


def test_registry_filters_are_opt_in_and_follow_the_decisions(tmp_path, monkeypatch):
    from g5ht_analysis.common import registry as R
    monkeypatch.setattr(U, 'fingerprint', lambda *a, **k: dict(FP))
    root = str(tmp_path)
    names = list(R.ALL)
    sensor = [n for n in names if R.ALL[n].group == 'g5ht']
    assert R.by_group('g5ht') == sensor and R.usable(root=root) == names           # nothing decided: nothing dropped
    assert R.usable(include_unreviewed=False, root=root) == []
    a, b, c = sensor[:3]
    U.save(R.ALL[a].nd2, 'not_usable', reasons=['too short'], root=root)
    U.save(R.ALL[b].nd2, 'usable', {'signal': True, 'locomotion': False}, root=root)
    U.save(R.ALL[c].nd2, 'unsure', note='?', root=root)
    assert a not in R.usable(root=root) and b in R.usable(root=root) and c in R.usable(root=root)
    assert b not in R.usable('locomotion', root=root) and b in R.usable('signal', root=root)
    assert R.usable(include_unreviewed=False, root=root) == [b]
    assert R.decision(b, root).aspects['locomotion'] is False
    assert R.by_group('g5ht') == sensor                                       # the default call is unchanged


# ----------------------------------------------------------------------------- synthetic recordings
def _bundle(name='date-1_strain-ISg5HT_worm001', T=600, enc=150, bad=0.05, kin=True, nir_format=2, pumps=True,
            duration=None):
    from g5ht_analysis.recqc.data import AXES, Bundle, Rec
    rng = np.random.default_rng(abs(hash(name)) % 1000)
    dt = 0.533 if duration is None else duration / (T - 1)
    t = np.arange(T) * dt
    ok = rng.random(T) >= bad
    step = (np.arange(T) >= (enc or T)).astype(float)
    A = {'t': t.astype(np.float32), 'frame_ok': ok, 'bad_reason_t': np.where(ok, 0, 2).astype(np.uint8),
         'S': (step + 0.05 * rng.standard_normal(T)).astype(np.float32),
         'zncc_patch_mean_t': np.full(T, 0.8, np.float32), 'zncc_tz': np.full((T, 39), 0.9, np.float32),
         'bad_tz': np.zeros((T, 39), bool), 'global_rfp': np.full(T, 50, np.float32), 'global_gfp': np.full(T, 5, np.float32),
         'missing_frac_t': np.zeros(T, np.float32), 'invalid_frac_t': np.zeros(T, np.float32),
         'pooled_cover_t': np.ones(T, np.float32), 'null_region_t': 0.01 * rng.standard_normal(T).astype(np.float32),
         'kymo_ap_t': (step[:, None] * np.ones(166) + 0.1 * rng.standard_normal((T, 166))).astype(np.float32),
         'ap_valid': np.ones(166, bool), 'pooled_ap_valid': np.ones(166, bool),
         'strip': rng.standard_normal((12, 66, 166)).astype(np.float32), 'strip_t': np.linspace(3, t[-1] - 3, 12).astype(np.float32)}
    A['pooled_kymo_ap_t'] = A['kymo_ap_t']
    for k in ('zmip_mean_pre', 'zmip_mean_post', 'zmip_max_pre', 'zmip_max_post'):
        if enc is not None:
            A[k] = rng.standard_normal((66, 166)).astype(np.float32)
    shape = {'z': (66, 166), 'y': (39, 166), 'x': (39, 66)}
    for pre in ('rfp_max', 'rfp_mean', 'gfp_max', 'gfp_mean', 'valid_count', 'snr_max', 'r0_mean'):
        for ax in AXES:
            A[f'{pre}_{ax}'] = rng.random(shape[ax]).astype(np.float32)
    A['beh_velocity'] = (20 * (1 - step) + rng.standard_normal(T)).astype(np.float32) / 1000
    A['beh_speed'] = np.abs(A['beh_velocity'])
    A['beh_reversal'] = np.zeros(T, np.float32)
    A['beh_pumping'] = (1 + 3 * step).astype(np.float32) if pumps else np.full(T, np.nan, np.float32)
    k_info, err = {}, 'no NIR results (nir/nir_rez.h5 and sync_results.h5)'
    if kin:
        err = ''
        for c in ('kin_frac', 'spline_frac', 'nose_frac', 'loco_frac', 'p_move', 'p_speed', 'p_all', 'nose_bending'):
            A[c] = np.ones(T, np.float32)
        for c in ('v_post', 'vpost_up', 'motion', 'motion_post', 'motion_trans', 'k_speed_um', 'nose_deg', 'nose_env', 'nose_f_spec'):
            A[c] = (1 + 0.3 * rng.standard_normal(T)).astype(np.float32)
        A['kp_frac'] = np.ones((T, 3), np.float32)
        A['n_nir'] = np.full(T, 10, np.int16)
        N = T * 10
        A['t20'] = np.linspace(0, t[-1], N).astype(np.float32)
        for c in ('v_post20', 'vpost_up20', 'speed20', 'vel20', 'motion20', 'nose_deg20', 'nose_env20'):
            A[c] = rng.standard_normal(N).astype(np.float32)
        A['nose_ok20'] = np.ones(N, bool)
        A['spline_ok20'] = np.ones(N, bool)
        k_info = {'fs': 20.0, 'n_frames': N, 'format_version': nir_format, 'basis': 'pooled', 'spline_frac': 1.0,
                  'analysed_frac': 1.0, 'loco_frac': 0.95, 'nose_ok_frac': 0.99, 'nose_qc': {'has_spline': 1.0, 'ok': 0.99},
                  'kp_frac': {'nose': 1.0, 'metacorpus': 1.0, 'grinder': 1.0}, 'glitch_frac': 0.0, 'glitch_at': 16.0,
                  'unmapped_frac': 0.0, 'nir_per_volume': 10.0, 'median_length_um': 780.0}
    meta = {'dataset': name, 'worm': '', 'group': 'g5ht', 'label': name, 'note': '', 'T': T, 'dt': dt, 'fps': 1 / dt,
            'duration_s': float(t[-1]), 'encounter_volume': enc, 't_enc': None if enc is None else float(t[enc]),
            'fingerprint': {**FP, 'nir_format': nir_format if kin else None}, 'kin': k_info, 'kin_error': err,
            'loco': {'stage_missing_frac': 0.4}, 'scorecard': {'verdict': 'PASS'}, 'log': [], 'stale': False,
            'pump_source': 'hand-labelled (nir/pumps.csv)' if pumps else 'none',
            'product': {'encounter': {'source': 'manual'}, 'encounter_suggestion': {'frame': (enc or 0) + 3, 'confident': True},
                        'baseline': {'source': 'pre_encounter'}, 'coverage': {'pooled_ap_valid_frac': 0.95,
                                                                            'pooled_footprint_valid_frac': 0.9,
                                                                            'pooled_kymo_noise_median': 0.02, 'kymo_noise_median': 0.05},
                        'frames': {'n_volumes_dropped': 0}, 'mask': {'pct_valid_of_tissue': 15.0},
                        'bleach_fit': {'rfp': {'loss_pct': 10.0}},
                        'null_region': {'noise_floor': {'std_pre': 0.02, 'floor_pre': 0.015}},
                        'posture_coupling': {'all': {'frac_variance': 0.1, 'median': 0.3, 'null_median': 0.13}}, 'patches': {'floor': 0.9}}}
    return Bundle(Rec(f'/data/x/{name}.nd2'), A, meta)


def test_checks_separate_a_good_recording_from_short_bad_untracked_and_unlabelled_ones():
    from g5ht_analysis.recqc import checks as CK
    good = CK.suggest(CK.run(_bundle()))
    assert good['verdict'] == 'usable' and all(good['aspects'].values())
    s = CK.suggest(CK.run(_bundle(bad=0.6)))                                 # most volumes bad
    assert s['verdict'] == 'not_usable' and not s['aspects']['signal'] and s['aspects']['locomotion']
    s = CK.suggest(CK.run(_bundle(T=150, enc=60)))                           # 80 s long
    assert s['verdict'] == 'not_usable'
    s = CK.suggest(CK.run(_bundle(kin=False, pumps=False)))                  # no NIR behaviour at all
    assert s['aspects']['signal'] and not s['aspects']['locomotion'] and not s['aspects']['posture_nose'] and not s['aspects']['pumping']
    s = CK.suggest(CK.run(_bundle(nir_format=1)))                            # old NIR file: velocity only
    assert not s['aspects']['locomotion'] and s['aspects']['posture_nose']
    s = CK.suggest(CK.run(_bundle(enc=None)))                                # no encounter label
    assert s['verdict'] == 'unsure' and not s['aspects']['encounter'] and s['aspects']['signal']
    row = CK.summary(_bundle(bad=0.6))
    assert row['n_fail'] >= 1 and 'bad volumes' in row['failed'] and row['suggested'] == 'not usable'
    assert {'aspect', 'check', 'status', 'value', 'rule', 'what it means'} <= set(CK.table(CK.run(_bundle())).columns)


@pytest.fixture
def tool_env(tmp_path, monkeypatch):
    """Three fake recordings (one without a QC cache), decisions in a temporary folder."""
    import matplotlib
    matplotlib.use('Agg')
    from g5ht_analysis.recqc import config as C, data as QD, tool as T
    bundles = {'date-1_strain-ISg5HT_worm001': _bundle('date-1_strain-ISg5HT_worm001'),
               'date-2_strain-ISg5HT_worm002': _bundle('date-2_strain-ISg5HT_worm002', bad=0.6, kin=False, pumps=False),
               'date-3_strain-ISg5HT_worm003': None}
    recs = [QD.Rec(f'/data/x/{n}.nd2') for n in bundles]

    def load(r, cfg=None):
        b = bundles[QD.rec(r).name if not isinstance(r, QD.Rec) else r.name]
        if b is None:
            raise FileNotFoundError('no QC cache')
        return b
    monkeypatch.setattr(QD, 'recordings', lambda cfg: list(recs))
    monkeypatch.setattr(QD, 'load', load)
    monkeypatch.setattr(QD, 'cache_state', lambda r, cfg: 'missing' if bundles[r.name] is None else 'ok')
    monkeypatch.setattr(U, 'fingerprint', lambda *a, **k: dict(FP))
    cfg = C.Config().with_(load=dict(decision_dir=str(tmp_path)))
    return cfg, T, recs, monkeypatch


def test_tool_refuses_incomplete_decisions_saves_tags_and_flags_stale_ones(tool_env):
    cfg, T, recs, monkeypatch = tool_env
    a, b, c = (r.name for r in recs)
    tool = T.ReviewTool(cfg)
    assert tool.cur == a and tool.last_error == '' and tool.todo() == [a, b]      # c has no QC cache: not in the list to do
    assert tool.tag(c).startswith('∅') and tool.tag(a) == '· '
    for panel in list(T.F.PANELS) + ['Checklist', 'Movies']:                      # every tab renders
        tool.show(panel)
        assert tool.last_error == '', panel
    assert tool.save() is None and 'verdict' in tool.msg.value                    # nothing chosen
    tool.use_suggestion()
    assert tool.current().verdict == 'usable' and tool.tag(a) == '·*' and tool.dirty == {a}
    tool.set_aspect('pumping', False)
    tool.set_range(0, 5000)
    assert tool.save() is None and 'not inside the recording' in tool.msg.value
    tool.set_range(0, 250)
    assert tool.save() is not None and tool.dirty == set() and tool.tag(a) == '✓ '
    d = U.load(recs[0].nd2, cfg.load.decision_dir)
    assert d.verdict == 'usable' and d.aspects['pumping'] is False and d.aspects['signal'] and d.t_range_s == (0.0, 250.0)
    # the bad recording: "not usable" needs a reason; its aspects are all saved as off
    tool.next_undecided()
    assert tool.cur == b
    tool.use_suggestion()
    assert tool.current().verdict == 'not_usable'
    assert tool.save() is None and 'say why' in tool.msg.value
    tool.set_reasons(['too many bad volumes', 'no NIR behaviour'])
    tool.save_and_next()
    d = U.load(recs[1].nd2, cfg.load.decision_dir)
    assert d.verdict == 'not_usable' and not any(d.aspects.values()) and tool.tag(b) == '✗ ' and tool.todo() == []
    # unsaved edits are discarded by reload
    tool.select(a)
    tool.set_verdict('unsure')
    assert a in tool.dirty
    tool.reload()
    assert tool.dirty == set() and tool.current().verdict == 'usable'
    # the data changes: a new tool shows the decision as stale and to be looked at again
    monkeypatch.setattr(U, 'fingerprint', lambda *a, **k: {**FP, 'preprocessed_at': '2026-12-24T00:00:00'})
    t2 = T.ReviewTool(cfg)
    assert t2.tag(a).startswith('!') and a in t2.todo() and 'changed since' in t2.info.value or t2.cur == a
    t2.select(a)
    assert 'look again' in t2.info.value and t2.save() is not None and t2.tag(a) == '✓ '
    # a damaged decision file is reported in the tool, not fatal
    with open(U.path(recs[1].nd2, cfg.load.decision_dir), 'w') as f:
        f.write('not json')
    t3 = T.ReviewTool(cfg, recording=None)
    assert t3.saved[b].error and t3.tag(b).startswith('!') and t3.last_error == ''


def test_cohort_table_lists_every_recording_with_its_decision(tool_env):
    cfg, T, recs, _ = tool_env
    from g5ht_analysis.recqc import figures as F
    U.save(recs[0].nd2, 'usable', {'signal': True}, root=cfg.load.decision_dir)
    df = F.cohort_table(cfg, recs)
    assert list(df.state) == ['ok', 'ok', 'no QC cache'] and df.decision.iloc[0] == 'usable'
    assert df.suggested.iloc[1] == 'not usable' and df.n_fail.iloc[1] >= 1
    assert json.loads(open(U.path(recs[0].nd2, cfg.load.decision_dir)).read())['fingerprint'] == FP
    fig = F.fig_contact(cfg, 'kymo', recs)
    assert len(fig.axes) >= 3
