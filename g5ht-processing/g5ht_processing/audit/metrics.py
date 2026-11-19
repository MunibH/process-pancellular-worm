"""The audit's evaluation metrics: the same numbers for every preprocessing variant.

Two layers:

* ``profile_metrics`` works on an A-P kymograph (signal per A-P column and volume) and is available for
  every variant, including projections;
* ``voxel_metrics`` works on a full stage-B result (3-D voxels) and adds coverage, bad volumes, SNR and
  the per-voxel noise numbers.

``METRICS`` documents every key: plain meaning, unit, and whether higher or lower is better. No ground
truth exists on real data, so "better" means: more of the worm usable, less noise, less coupling to
movement, a flat baseline, and an encounter response that is not shrunk.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..preproc.params import EXCL, FRAME_BAD
from ..preproc.posture import coupling_index

# key -> (label, unit, direction: +1 higher is better, -1 lower is better, 0 informative, description)
METRICS = {
    # coverage
    'footprint_valid_frac': ('valid footprint', '% of worm outline', +1, 'share of the worm\'s 2-D outline with a usable signal'),
    'ap_valid_frac': ('valid A-P extent', '% of worm length', +1, 'share of the A-P axis with a value in >= 80 % of good volumes'),
    'valid_3d_frac': ('valid voxels (3-D)', '% of in-mask voxels', +1, 'share of the voxels inside the 2-D mask (all z-planes) that are kept'),
    'n_valid_z_planes': ('z-planes with signal', 'planes', +1, 'z-planes holding at least 5 % of the valid voxels of the best plane'),
    'finite_frac': ('values present', '% of good volumes', +1, 'share of (good volume, valid A-P column) pairs that have a value'),
    # bad volumes
    'bad_frame_frac': ('volumes dropped', '% of volumes', -1, 'volumes preprocessing discarded for any reason'),
    'longest_bad_run_s': ('longest dropped run', 's', -1, 'longest stretch of consecutive dropped volumes'),
    'n_long_gaps': ('gaps not filled', 'count', -1, 'dropped runs longer than the gap-fill limit (remain empty in the filtered signal)'),
    'bad_sample_frac': ('samples flagged', '% of samples', 0, 'single voxel-volume samples removed inside valid voxels'),
    # noise
    'kymo_noise': ('A-P profile noise', 'dR/R0', -1, 'frame-to-frame noise of an A-P column (std of consecutive differences / sqrt 2), median over columns'),
    'global_noise': ('global trace noise', 'dR/R0', -1, 'frame-to-frame noise of the mean over the A-P axis'),
    'voxel_noise': ('voxel noise', 'dR/R0', -1, 'per-sample noise of a voxel (std of unfiltered minus filtered signal), median over valid voxels'),
    'expected_noise': ('expected voxel noise', 'fraction of GFP', -1, 'photon-noise model: per-sample noise relative to the GFP level, median over valid voxels'),
    # signal to noise
    'snr_median': ('voxel SNR', 'ratio', +1, 'variance of the filtered signal over the variance of what the filter removed, median over valid voxels'),
    'coherence_median': ('local coherence', 'correlation', +1, 'correlation of a voxel with the mean of its neighbours, median over valid voxels'),
    'response': ('encounter response', 'dR/R0', 0, 'post-encounter mean minus pre-encounter mean, median over A-P columns'),
    'response_over_pre_std': ('response / pre-encounter std', 'ratio', +1, 'encounter response divided by the std over time before the encounter, median over A-P columns'),
    'global_response_over_pre_std': ('global response / pre std', 'ratio', +1, 'same for the mean over the A-P axis'),
    'rise_time_s': ('rise time', 's', 0, 'time after the encounter for the global trace to reach half of its post-encounter median'),
    'late_minus_early_post': ('late minus early (post)', 'dR/R0', 0, 'global mean in the last third of the post-encounter period minus the first third (slow drift or decay)'),
    # motion artifact
    'posture_coupling': ('posture coupling', 'correlation', -1, 'how strongly the A-P pattern follows body posture (median max |r| with the body angles)'),
    'posture_coupling_null': ('posture coupling (chance)', 'correlation', 0, 'the same with the posture shifted in time: the level expected by chance'),
    'posture_variance_frac': ('variance explained by posture', 'fraction', -1, 'held-out fraction of the A-P pattern\'s variance predicted from posture'),
    'corr_speed_pre': ('correlation with speed (pre)', 'correlation', 0, 'correlation of the global trace with locomotion speed before the encounter; near 0 is better'),
    'corr_zncc_pre': ('correlation with registration quality (pre)', 'correlation', 0, 'correlation of the global trace with the patch ZNCC before the encounter; near 0 is better'),
    'fast_slow_noise_ratio': ('noise when moving fast / slow', 'ratio', -1, 'A-P profile noise in the fastest third of volumes over the slowest third; 1 = movement adds no noise'),
    'null_std_over_floor': ('null region std / noise floor (pre)', 'ratio', -1, 'pre-encounter std of the region without release sites over its noise floor (needs ROI labels); 1 = pure noise'),
    'null_r_zncc_pre': ('null region vs registration (pre)', 'correlation', 0, 'correlation of the null-region trace with registration quality; near 0 is better'),
    'nuisance_var_frac': ('fast GFP variance removed', 'fraction', 0, 'share of the fast GFP variance explained by the RFP-derived regressors, median over valid voxels'),
    # baseline
    'pre_median': ('pre-encounter level', 'dR/R0', 0, 'median of the A-P profile before the encounter; should be 0'),
    'pre_std': ('pre-encounter std', 'dR/R0', -1, 'std over time before the encounter, median over A-P columns (noise plus artifact)'),
    'pre_spread_voxels': ('baseline spread across voxels', 'dR/R0', -1, 'interquartile range across valid voxels of their pre-encounter mean; should be small'),
    'frac_negative_post': ('negative after the encounter', '% of values', 0, 'share of post-encounter A-P values below 0'),
    'top_voxel_variance_share': ('variance in the top 0.1 % of voxels', '% of variance', -1, 'a few ill-conditioned voxels should not carry the variance'),
    # controls (no encounter)
    'time_std': ('std over time', 'dR/R0', -1, 'std over time of an A-P column, median over columns (GFP control: should be small)'),
    'abs_median': ('distance of the median from 0', 'dR/R0', -1, 'absolute median of the A-P profile (GFP control: should be 0)'),
}
PERCENT = {'footprint_valid_frac', 'ap_valid_frac', 'valid_3d_frac', 'finite_frac', 'bad_frame_frac', 'bad_sample_frac',
           'frac_negative_post', 'top_voxel_variance_share'}


def _q():
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter('ignore')
    return w


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def diff_noise(K, ok, rows=None):
    """Frame-to-frame noise per column: std of differences between consecutive GOOD volumes / sqrt 2.
    ``rows`` (T,) bool restricts to pairs whose both volumes are selected."""
    sel = ok if rows is None else (ok & rows)
    pair = sel[1:] & sel[:-1]
    if pair.sum() < 5:
        return np.full(K.shape[1], np.nan)
    d = (K[1:] - K[:-1])[pair]
    return np.nanstd(d, axis=0) / np.sqrt(2)


def _corr(a, b):
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 20 or np.nanstd(a[f]) == 0 or np.nanstd(b[f]) == 0:
        return None
    return _f(np.corrcoef(a[f], b[f])[0, 1])


def bad_runs(frame_ok):
    """Lengths (in volumes) of the runs of dropped volumes."""
    bad = ~np.asarray(frame_ok, bool)
    d = np.diff(np.r_[0, bad.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def profile_metrics(kymo, ap_valid, frame_ok, t_s, fps, enc=None, window=None, speed=None, zncc_t=None, angles=None) -> dict:
    """Metrics of one A-P kymograph.

    Args:
        kymo: (T, W) dR/R0 per volume and A-P column (NaN = no value).
        ap_valid: (W,) columns counted as valid.
        frame_ok: (T,) good volumes; t_s: (T,) seconds; fps: volumes per second.
        enc: encounter volume or None; window: (start, stop) baseline window or None.
        speed: (T,) locomotion speed or None; zncc_t: (T,) registration quality or None;
        angles: (T, S) body angles or None.
    """
    w = _q()
    try:
        ok = np.asarray(frame_ok, bool)
        T = len(ok)
        cols = np.asarray(ap_valid, bool)
        K = np.asarray(kymo, float)[:, cols]
        idx = np.arange(T)
        m = {}
        if K.shape[1] == 0:
            return m
        glob = np.where(ok, np.nanmean(K, axis=1), np.nan)
        m['kymo_noise'] = _f(np.nanmedian(diff_noise(K, ok)))
        m['global_noise'] = _f(diff_noise(glob[:, None], ok)[0])
        m['finite_frac'] = _f(np.isfinite(K[ok]).mean()) if ok.any() else None
        if enc is not None and 0 < enc < T:
            stop = window[1] if window else enc
            pre = ok & (idx < stop)
            post = ok & (idx > enc + int(round(10 * fps)))
            if pre.sum() >= 10 and post.sum() >= 10:
                sd = np.nanstd(K[pre], axis=0)
                resp = np.nanmean(K[post], axis=0) - np.nanmean(K[pre], axis=0)
                m.update(pre_median=_f(np.nanmedian(K[pre])), pre_std=_f(np.nanmedian(sd)), response=_f(np.nanmedian(resp)),
                         response_over_pre_std=_f(np.nanmedian(resp / sd)),
                         frac_negative_post=_f((K[post] < 0).sum() / max(np.isfinite(K[post]).sum(), 1)))
                gsd = np.nanstd(glob[pre])
                gresp = np.nanmean(glob[post]) - np.nanmean(glob[pre])
                m['global_response_over_pre_std'] = _f(gresp / gsd) if gsd > 0 else None
                pi = np.flatnonzero(post)
                third = max(1, len(pi) // 3)
                m['late_minus_early_post'] = _f(np.nanmean(glob[pi[-third:]]) - np.nanmean(glob[pi[:third]]))
                half = np.nanmean(glob[pre]) + 0.5 * (np.nanmedian(glob[post]) - np.nanmean(glob[pre]))
                after = np.flatnonzero(ok & (idx >= enc) & (glob >= half))
                m['rise_time_s'] = _f(t_s[after[0]] - t_s[enc]) if after.size and gresp > 0 else None
            ref = pre
        else:
            m.update(time_std=_f(np.nanmedian(np.nanstd(K[ok], axis=0))), abs_median=_f(abs(np.nanmedian(K[ok]))))
            ref = ok
        if speed is not None and np.isfinite(np.asarray(speed, float)[ref]).sum() >= 30:
            sp = np.asarray(speed, float)[:T]
            m['corr_speed_pre'] = _corr(glob[ref], sp[ref])
            lo, hi = np.nanpercentile(sp[ref], [33.3, 66.7])
            fast = np.nanmedian(diff_noise(K, ok, ref & (sp >= hi)))
            slow = np.nanmedian(diff_noise(K, ok, ref & (sp <= lo)))
            m['fast_slow_noise_ratio'] = _f(fast / slow) if slow and np.isfinite(slow) and slow > 0 else None
        if zncc_t is not None:
            m['corr_zncc_pre'] = _corr(glob[ref], np.asarray(zncc_t, float)[:T][ref])
        if angles is not None and np.ndim(angles) == 2:
            try:
                ci = coupling_index(np.where(cols[None], np.asarray(kymo, float), np.nan), np.asarray(angles)[:T], fps, ok, enc)
                a = ci.get('all')
                if a:
                    m.update(posture_coupling=_f(a['median']), posture_coupling_null=_f(a['null_median']),
                             posture_variance_frac=_f(a['frac_variance']) if a.get('frac_variance') is not None else None)
                if ci.get('pre'):
                    m['posture_coupling_pre'] = _f(ci['pre']['median'])
            except Exception as e:  # noqa: BLE001  (a metric must not kill the record)
                m['posture_coupling_error'] = f'{type(e).__name__}: {e}'
        return m
    finally:
        w.__exit__(None, None, None)


def sole_reasons(reason, tissue) -> dict:
    """{reason: fraction of in-mask voxels excluded for that reason alone}, plus 'valid' and 'several reasons'."""
    r = np.asarray(reason)[tissue]
    n = max(r.size, 1)
    out = {k: float((r == b).sum() / n) for k, b in EXCL.items() if k != 'outside_tissue'}
    out['valid'] = float((r == 0).sum() / n)
    out['several reasons'] = max(0.0, 1.0 - out['valid'] - sum(v for k, v in out.items() if k != 'valid'))
    return out


def voxel_metrics(res, max_fill_s: float = 3.0) -> dict:
    """Metrics that need the 3-D stage-B result ``res`` (in-memory namespace of ``run_signal``)."""
    w = _q()
    try:
        meta = res.meta
        ok = np.asarray(res.frame_ok, bool)
        T = len(ok)
        fps = float(res.fps)
        v = np.asarray(res.valid_mask, bool)
        cov = meta.get('coverage') or {}
        br = np.asarray(res.bad_reason_t)
        runs = bad_runs(ok)
        per_z = v.sum((1, 2))
        m = {
            'n_valid_voxels': int(v.sum()), 'valid_3d_frac': meta['mask']['pct_valid_of_tissue'] / 100.0,
            'footprint_valid_frac': cov.get('footprint_valid_frac'), 'ap_valid_frac': cov.get('ap_valid_frac'),
            'pooled_footprint_valid_frac': cov.get('pooled_footprint_valid_frac'),
            'pooled_ap_valid_frac': cov.get('pooled_ap_valid_frac'),
            'n_valid_z_planes': int((per_z >= 0.05 * max(per_z.max(), 1)).sum()),
            'bad_frame_frac': _f((~ok).mean()),
            **{f'bad_{k}_frac': _f(((br & b) > 0).mean()) for k, b in FRAME_BAD.items()},
            'longest_bad_run_s': _f(runs.max() / fps) if runs.size else 0.0,
            'n_long_gaps': int((runs > round(max_fill_s * fps)).sum()),
            'baseline_source': (meta.get('baseline') or {}).get('source'),
            'encounter': (meta.get('encounter') or {}).get('frame'),
            'encounter_source': (meta.get('encounter') or {}).get('source'),
        }
        if v.any():
            m.update(snr_median=_f(np.nanmedian(res.snr_map[v])), coherence_median=_f(np.nanmedian(res.coherence_map[v])),
                     voxel_noise=_f(np.nanmedian(res.noise_map[v])), expected_noise=_f(np.nanmedian(res.expected_noise[v])),
                     nuisance_var_frac=_f(np.nanmedian(res.nuisance_var_frac[v])))
            bs = np.asarray(res.bad_sample)[ok][:, v]
            m['bad_sample_frac'] = _f((bs > 0).mean()) if bs.size else None
            X = np.asarray(res.dRR0_filtered)[:, v]
            var = np.nanvar(X[ok], axis=0)
            var = var[np.isfinite(var)]
            if var.size > 1000 and var.sum() > 0:
                m['top_voxel_variance_share'] = _f(np.sort(var)[-max(1, var.size // 1000):].sum() / var.sum())
            win = (meta.get('baseline') or {}).get('window')
            enc = m['encounter']
            if win or enc:
                pre = ok & (np.arange(T) < (win[1] if win else enc))
                if pre.sum() >= 10:
                    pm = np.nanmean(X[pre], axis=0)
                    q1, q3 = np.nanpercentile(pm, [25, 75])
                    m['pre_spread_voxels'] = _f(q3 - q1)
        nf = (meta.get('null_region') or {}).get('noise_floor') or {}
        if nf.get('std_pre') and nf.get('floor_pre'):
            m['null_std_over_floor'] = _f(nf['std_pre'] / nf['floor_pre'])
            m['null_r_zncc_pre'] = nf.get('r_zncc_pre')
        tissue = (np.asarray(res.exclude_reason) & EXCL['outside_tissue']) == 0
        m['sole_reason'] = sole_reasons(res.exclude_reason, tissue)
        return m
    finally:
        w.__exit__(None, None, None)
