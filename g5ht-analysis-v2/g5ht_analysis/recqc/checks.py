"""Automatic checks of one recording (notebook 25). They are a guide for where to look: the decision is made by
hand and saved separately (``common.usable``).

    run(b, cfg)        -> list of ``Check`` (aspect, item, status, value, rule, meaning)
    table(checks)      -> DataFrame
    suggest(checks)    -> {'verdict': 'usable' | 'not_usable' | 'unsure', 'aspects': {aspect: bool}, 'why': [...]}
    summary(b, cfg)    -> one flat row of numbers for the cohort table

status: 'ok' | 'warn' | 'fail' | 'info' (a number worth seeing, not judged) | 'na' (cannot be checked: missing input).
Every threshold is in ``cfg.check``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common.usable import ASPECTS
from .config import Config
from .data import BAD_BITS, Bundle

ORDER = {'fail': 0, 'warn': 1, 'na': 2, 'ok': 3, 'info': 4}
SYMBOL = {'ok': '✓', 'warn': '!', 'fail': '✗', 'info': '·', 'na': '–'}
COLOR = {'ok': '#1b7837', 'warn': '#b35806', 'fail': '#b2182b', 'info': '#555555', 'na': '#888888'}


@dataclass
class Check:
    aspect: str          # one of common.usable.ASPECTS
    item: str
    status: str
    value: str
    rule: str = ''       # the thresholds, in words
    meaning: str = ''    # what it measures and why it matters
    key: bool = False    # a key check: a warning here makes the suggestion "unsure"


KEY_CHECKS = ('duration', 'bad volumes', 'valid A-P extent', 'registration', 'encounter label', 'time after encounter')


def _lohi(x, warn, fail, higher_is_bad=True) -> str:
    """Status of a number against warn / fail thresholds (fail may be None)."""
    if x is None or not np.isfinite(x):
        return 'na'
    if higher_is_bad:
        return 'fail' if fail is not None and x > fail else 'warn' if x > warn else 'ok'
    return 'fail' if fail is not None and x < fail else 'warn' if x < warn else 'ok'


def _pct(x) -> str:
    return '–' if x is None or not np.isfinite(x) else f'{100 * x:.0f} %'


def _f(x, nd=2, unit='') -> str:
    return '–' if x is None or not np.isfinite(x) else f'{x:.{nd}f}{unit}'


def bad_fractions(b: Bundle) -> dict:
    """Fraction of volumes flagged for each reason (a volume can carry several) and 'any'."""
    r = b.get('bad_reason_t')
    out = {'any': float(np.mean(~b.ok))}
    if r is not None:
        r = r.astype(int)
        out.update({k: float(np.mean((r & bit) > 0)) for k, bit in BAD_BITS.items()})
    return out


def run(b: Bundle, cfg: Config | None = None) -> list:
    cc = (cfg or Config()).check
    m, out = b.meta, []
    add = lambda *a, **k: out.append(Check(*a, **k))                         # noqa: E731
    cov, frames, mask = b.prod('coverage'), b.prod('frames'), b.prod('mask')
    # ------------------------------------------------------------- signal
    dur = m['duration_s']
    add('signal', 'duration', _lohi(dur, cc.duration_warn_s, cc.duration_fail_s, False), f'{dur:.0f} s',
        f'warn < {cc.duration_warn_s:.0f} s, fail < {cc.duration_fail_s:.0f} s',
        'length of the recording; short recordings cannot support windows, shifts or lags')
    bf = bad_fractions(b)
    worst = max(((k, v) for k, v in bf.items() if k != 'any'), key=lambda kv: kv[1], default=('', 0.0))
    add('signal', 'bad volumes', _lohi(bf['any'], cc.bad_frames_warn, cc.bad_frames_fail), _pct(bf['any'])
        + (f' (mostly {worst[0]}: {_pct(worst[1])})' if worst[1] > 0 else ''),
        f'warn > {_pct(cc.bad_frames_warn)}, fail > {_pct(cc.bad_frames_fail)}',
        'volumes dropped from every analysis (registration, intensity, missing data, start-up, or marked by hand)')
    nd = int(frames.get('n_volumes_dropped') or 0)
    add('signal', 'volumes never acquired', _lohi(nd / max(b.T, 1), cc.dropped_warn, None),
        f'{nd} ({100 * nd / max(b.T, 1):.1f} %)', f'warn > {_pct(cc.dropped_warn)}',
        'volumes missing from the registered movie (counted among the bad volumes)')
    ap = cov.get('pooled_ap_valid_frac', cov.get('ap_valid_frac'))
    add('signal', 'valid A-P extent', _lohi(ap, cc.ap_valid_warn, cc.ap_valid_fail, False), _pct(ap),
        f'warn < {_pct(cc.ap_valid_warn)}, fail < {_pct(cc.ap_valid_fail)}',
        'fraction of the head\'s A-P columns with a usable signal (photon-pooled product): what the kymograph covers')
    fp = cov.get('pooled_footprint_valid_frac', cov.get('footprint_valid_frac'))
    add('signal', 'valid footprint', _lohi(fp, cc.footprint_warn, None, False), _pct(fp),
        f'warn < {_pct(cc.footprint_warn)}', 'fraction of the tissue\'s 2-D footprint with a usable signal')
    pv = mask.get('pct_valid_of_tissue')
    add('signal', 'valid voxels', 'info', '–' if pv is None else f'{pv:.0f} % of tissue voxels',
        '', 'voxels passing every per-voxel test (3-D). Low is normal: most voxels are dim')
    z = b.get('zncc_patch_mean_t')
    zf = bf.get('zncc')
    med = '' if z is None or not np.isfinite(z).any() else f' (median local score {np.nanmedian(z):.2f})'
    add('signal', 'registration', _lohi(zf, cc.zncc_bad_warn, cc.zncc_bad_fail),
        ('–' if zf is None else f'{_pct(zf)} of volumes flagged for registration') + med,
        f'warn > {_pct(cc.zncc_bad_warn)}, fail > {_pct(cc.zncc_bad_fail)}',
        'volumes in which too many planes do not match the reference after registration. The local score (1 = '
        'identical) has no fixed good value: compare it between recordings and watch for stretches where it drops')
    bl = (b.prod('bleach_fit').get('rfp') or {}).get('loss_pct')
    add('signal', 'RFP bleaching', _lohi(bl, cc.bleach_warn_pct, cc.bleach_fail_pct), _f(bl, 0, ' %'),
        f'warn > {cc.bleach_warn_pct:.0f} %, fail > {cc.bleach_fail_pct:.0f} %',
        'red reference lost over the recording (fit); strong bleaching distorts the ratio')
    nf = (b.prod('null_region').get('noise_floor') or {})
    ratio = nf['std_pre'] / nf['floor_pre'] if nf.get('std_pre') and nf.get('floor_pre') else None
    add('signal', 'null region', _lohi(ratio, cc.null_ratio_warn, None), '–' if ratio is None else f'×{ratio:.1f} its noise floor',
        f'warn > ×{cc.null_ratio_warn:g}',
        'a region expected to show no serotonin signal (procorpus): fluctuations above its noise floor before the '
        'encounter are artifact (motion, registration)')
    pc = (b.prod('posture_coupling').get('all') or {})
    fv = pc.get('frac_variance')
    add('signal', 'posture coupling', _lohi(fv, cc.posture_var_warn, None),
        '–' if fv is None else f"{_pct(fv)} of variance (median r {pc.get('median', float('nan')):.2f}, null {pc.get('null_median', float('nan')):.2f})",
        f'warn > {_pct(cc.posture_var_warn)}',
        'how much of the signal follows body posture. Also present in GFP controls, so it is artifact, not serotonin')
    S = b['S'].astype(float)
    noise = cov.get('pooled_kymo_noise_median', cov.get('kymo_noise_median'))
    if np.isfinite(S).sum() > 10 and noise:
        dr = float(np.nanpercentile(S, 99) - np.nanpercentile(S, 1)) / float(noise)
        add('signal', 'signal range', _lohi(dr, cc.dynamic_range_warn, None, False), f'×{dr:.1f} the kymograph noise',
            f'warn < ×{cc.dynamic_range_warn:g}',
            'spread of the global signal S (1st to 99th percentile) relative to the noise of one kymograph column. '
            'Low is expected for GFP controls')
    # ------------------------------------------------------------- encounter
    enc = b.prod('encounter')
    if b.t_enc is None:
        add('encounter', 'encounter label', 'fail', 'none', 'fail when there is no label',
            'the volume at which the worm reaches food. Without it nothing can be aligned and the baseline is a '
            'percentile of the whole recording')
    else:
        src = enc.get('source', '?')
        add('encounter', 'encounter label', 'warn' if src == 'auto' else 'ok',
            f"{b.t_enc:.0f} s (volume {m['encounter_volume']}, {src})"
            + ('' if src == 'manual' else ': not confirmed by hand in qc/encounter.json'),
            'warn when it is only the automatic estimate',
            'where the encounter is and where it comes from: a hand label (manual), the value noted at acquisition '
            '(metadata), or the automatic changepoint estimate (auto)')
        post = m['duration_s'] - b.t_enc
        add('encounter', 'time after encounter', _lohi(post, cc.post_warn_s, None, False), f'{post:.0f} s',
            f'warn < {cc.post_warn_s:.0f} s', 'how much of the response was recorded')
        n_pre = int(np.sum(b.ok[:m['encounter_volume']]))
        bsrc = b.prod('baseline').get('source', '?')
        add('encounter', 'baseline', 'ok' if (bsrc == 'pre_encounter' and n_pre >= cc.pre_frames_warn) else 'warn',
            f'{n_pre} good volumes before the encounter; baseline = {bsrc}',
            f'warn < {cc.pre_frames_warn} volumes or a baseline that is not pre-encounter',
            'ΔR/R0 is measured against the pre-encounter level; too few good volumes there = an uncertain baseline')
        sug = b.prod('encounter_suggestion')
        if sug.get('frame') is not None:
            d = abs(int(sug['frame']) - int(m['encounter_volume'])) * b.dt
            add('encounter', 'agrees with automatic estimate', _lohi(d, cc.suggestion_tol_s, None),
                f"{d:.0f} s apart (estimate {'confident' if sug.get('confident') else 'not confident'})",
                f'warn > {cc.suggestion_tol_s:.0f} s',
                'distance between the label and the changepoint estimated from pumping, speed and signal')
    # ------------------------------------------------------------- locomotion
    k = m.get('kin') or {}
    fmt = (m.get('fingerprint') or {}).get('nir_format')
    v = b.get('beh_velocity')
    if fmt is None:
        add('locomotion', 'NIR behaviour', 'fail', 'no NIR results', 'fail when missing',
            'velocity, speed, posture and nose all come from the NIR camera pipeline')
    else:
        add('locomotion', 'velocity version', 'ok' if fmt >= 2 else 'fail', f'NIR file format {fmt}',
            'fail for format 1', 'format 1 files have a sign error in velocity and reversals (speed and posture are fine)')
        fin = None if v is None else float(np.mean(np.isfinite(v)))
        add('locomotion', 'velocity available', 'fail' if v is None else _lohi(fin, cc.vel_finite_warn, cc.vel_finite_fail, False),
            'not in the product' if v is None else _pct(fin) + ' of volumes',
            f'warn < {_pct(cc.vel_finite_warn)}, fail < {_pct(cc.vel_finite_fail)}',
            'volumes with a velocity (needs stage position and confident keypoints)')
        if k:
            add('locomotion', 'sync', _lohi(k.get('unmapped_frac'), cc.unmapped_warn, cc.unmapped_fail),
                f"{_pct(k.get('unmapped_frac'))} of volumes without NIR frames; {k.get('nir_per_volume', 0):.0f} frames per volume",
                f'warn > {_pct(cc.unmapped_warn)}, fail > {_pct(cc.unmapped_fail)}',
                'every confocal volume should map to ~10 NIR frames')
            sm = (m.get('loco') or {}).get('stage_missing_frac')
            add('locomotion', 'stage position', 'info', _pct(sm) + ' of NIR frames without a stage sample', '',
                'the stage is logged slower than the camera (about 40 % is normal); gaps up to 1 s are interpolated')
    # ------------------------------------------------------------- posture and nose
    if k:
        add('posture_nose', 'centreline', _lohi(k.get('spline_frac'), cc.spline_warn, cc.spline_fail, False),
            f"{_pct(k.get('spline_frac'))} of NIR frames ({_pct(k.get('analysed_frac'))} long enough and off the image edge)",
            f'warn < {_pct(cc.spline_warn)}, fail < {_pct(cc.spline_fail)}',
            'frames with a fitted centreline; v_posture, motion energy and nose bending need it')
        add('posture_nose', 'nose checks', _lohi(k.get('nose_ok_frac'), cc.nose_ok_warn, cc.nose_ok_fail, False),
            _pct(k.get('nose_ok_frac')) + ' of NIR frames',
            f'warn < {_pct(cc.nose_ok_warn)}, fail < {_pct(cc.nose_ok_fail)}',
            'frames where the head is long enough, off the edge, and the centreline nose agrees with the keypoint nose')
        kp = min((k.get('kp_frac') or {'': np.nan}).values())
        add('posture_nose', 'keypoint confidence', _lohi(kp, cc.kp_conf_warn, None, False),
            ', '.join(f'{n} {_pct(x)}' for n, x in (k.get('kp_frac') or {}).items()),
            f'warn < {_pct(cc.kp_conf_warn)} for any keypoint', 'frames with a confident nose / metacorpus / grinder keypoint')
        add('posture_nose', 'tracking glitches', _lohi(k.get('glitch_frac'), cc.glitch_warn, None),
            f"{100 * k.get('glitch_frac', 0):.1f} % of v_posture samples above {k.get('glitch_at', float('nan')):.0f} rad/s",
            f'warn > {_pct(cc.glitch_warn)}', 'implausibly fast posture change = the centreline jumped')
        add('posture_nose', 'eigenworm basis', 'ok' if k.get('basis') == 'pooled' else 'warn', str(k.get('basis')),
            'warn unless pooled', 'v_posture is comparable across recordings only on the pooled basis')
    else:
        add('posture_nose', '20 Hz kinematics', 'fail', m.get('kin_error') or 'not available', 'fail when missing',
            'v_posture, motion energy and nose bending need the NIR centreline')
    # ------------------------------------------------------------- pumping
    p = b.get('beh_pumping')
    cover = None if p is None else float(np.mean(np.isfinite(p)))
    if m.get('pump_source', 'none') == 'none' or not cover:
        add('pumping', 'pumping labels', 'fail', 'not labelled', 'fail when there are no labels',
            'pumping is counted from hand-labelled pump times (nir/pumps.csv)')
    else:
        add('pumping', 'pumping labels', _lohi(cover, cc.pump_cover_warn, None, False), _pct(cover) + ' of volumes covered',
            f'warn < {_pct(cc.pump_cover_warn)}', 'part of the recording inside the labelled span')
    if m.get('stale'):
        add('signal', 'QC cache', 'warn', 'older than the product', 'warn when stale',
            'the product or the NIR file changed after this cache was built: rebuild it (notebook 24)')
    for c in out:
        c.key = c.item in KEY_CHECKS
    return out


def table(checks):
    import pandas as pd
    return pd.DataFrame([{'aspect': c.aspect, 'check': c.item + (' *' if c.key else ''), 'status': c.status,
                          'value': c.value, 'rule': c.rule, 'what it means': c.meaning} for c in checks])


def styled(checks):
    """The check table coloured by status (for display in a notebook)."""
    df = table(checks)
    return df.style.map(lambda s: f'color: {COLOR.get(s, "")}; font-weight: bold', subset=['status']).hide(axis='index')


def suggest(checks) -> dict:
    """What the checks alone would say. An aspect is suggested usable when none of its checks fails. The verdict is
    'not_usable' when a signal check fails; 'unsure' when the encounter fails or a KEY check warns (``KEY_CHECKS``:
    duration, bad volumes, valid A-P extent, registration, encounter label, time after encounter); else 'usable'.
    Other warnings are listed but do not change the suggestion. Only a starting point for the decision."""
    by = {a: [c for c in checks if c.aspect == a] for a in ASPECTS}
    aspects = {a: not any(c.status == 'fail' for c in cs) for a, cs in by.items()}
    why = [f'{c.aspect}: {c.item} = {c.value}' for c in checks if c.status in ('fail', 'warn')]
    if not aspects['signal']:
        verdict = 'not_usable'
    elif not aspects['encounter'] or any(c.status == 'warn' and c.key for c in checks):
        verdict = 'unsure'
    else:
        verdict = 'usable'
    return {'verdict': verdict, 'aspects': aspects, 'why': why}


def summary(b: Bundle, cfg: Config | None = None, checks=None) -> dict:
    """One flat row for the cohort table."""
    checks = run(b, cfg) if checks is None else checks
    s = suggest(checks)
    m, k, cov = b.meta, b.meta.get('kin') or {}, b.prod('coverage')
    n = {st: sum(c.status == st for c in checks) for st in ('fail', 'warn')}
    return {'recording': b.label, 'worm': m.get('worm') or '', 'group': m.get('group'), 'duration_s': round(m['duration_s']),
            'encounter_s': None if b.t_enc is None else round(b.t_enc), 'bad_volumes': round(float(np.mean(~b.ok)), 3),
            'ap_valid': cov.get('pooled_ap_valid_frac', cov.get('ap_valid_frac')),
            'behaviour': 'ok' if k else 'none', 'nose_ok': k.get('nose_ok_frac'),
            'scorecard': (m.get('scorecard') or {}).get('verdict', ''), 'n_fail': n['fail'], 'n_warn': n['warn'],
            'failed': '; '.join(f'{c.item}' for c in checks if c.status == 'fail'),
            'suggested': s['verdict'].replace('_', ' '),
            **{f'ok_{a}': v for a, v in s['aspects'].items()}}
