"""The audit catalogue: every preprocessing step, in pipeline order, with the options compared at it.

One-factor-at-a-time: a variant changes only the parameters of its own step; everything else stays
at the dataset's default (``resolve_params``: dataclass defaults + the dataset's ``params.json``).
``default`` is that default run and is shared by every step. ``custom`` is the user's combination.

A variant is ``Variant(name, label, overrides, kind)``:

* ``kind='signal'``     only stage-B parameters change: reuses the dataset's ``extract.zarr``.
* ``kind='extract'``    a stage-A parameter changes: the registered movie is re-read into a temporary cache.
* ``kind='projection'`` no pipeline run: a different way of collapsing the default run to 2-D / A-P
                        (computed by ``audit/pooling.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..preproc.params import EXTRACT_FIELDS, PreprocParams


@dataclass(frozen=True)
class Variant:
    name: str                       # folder name of the record
    label: str                      # short human label
    overrides: dict = field(default_factory=dict)
    kind: str = 'signal'            # 'signal' | 'extract' | 'projection'
    note: str = ''                  # one line: what this option does differently


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    what: str                       # what the step does, in plain words
    look_for: str                   # how to read the comparison
    variants: tuple                 # Variant, default first (a Variant named 'default' means the shared run)
    metrics: tuple = ()             # metric keys this step is mostly about (shown first in the table)


DEFAULT = Variant('default', 'default', {}, 'signal', 'the pipeline as it runs today')


def _v(name, label, note='', kind=None, **ov):
    k = kind or ('extract' if any(f in EXTRACT_FIELDS for f in ov) else 'signal')
    return Variant(name, label, ov, k, note)


STEPS = (
    Step('background', '1. Background subtraction (stage A)',
         'Camera offset and out-of-focus haze are estimated from pixels just outside the worm and subtracted from '
         'both channels before anything else. GFP is only a few counts above background, so a small error here '
         'changes the ratio a lot.',
         'The pre-encounter signal should be flat and near 0 along the whole A-P axis. A wrong background shows as a '
         'slow drift, an A-P gradient in the baseline, or a response that scales with the haze.',
         (DEFAULT,
          _v('bg_ap_percentile', 'A-P profile, median', 'same A-P profile, but the median of the annulus instead of the trimmed mean',
             bg_stat='percentile'),
          _v('bg_global', 'one value per frame', 'a single background value per frame and plane (no A-P profile)', bg_mode='global'),
          _v('bg_ap_fast', 'A-P profile, 3 s smoothing', 'background follows faster changes (3 s instead of 10 s)', bg_smooth_s=3.0)),
         ('pre_median', 'pre_std', 'kymo_noise', 'response_over_pre_std')),
    Step('binning', '2. Binning and tissue mask (stage A)',
         'Native pixels (0.36 um) are averaged in blocks to gain photons per voxel, and only pixels inside the '
         'tissue mask (anatomical outline AND bright enough in RFP) are used.',
         'Larger bins: less noise per voxel and more valid voxels, but coarser maps and more mixing of tissue with '
         'background at the edges. A stricter tissue threshold removes dim voxels before they can add noise.',
         (DEFAULT,
          _v('bin2', '2 x 2 binning (0.72 um)', 'finer voxels, fewer photons each', bin_hw=2),
          _v('bin5', '5 x 5 binning (1.8 um)', 'coarser voxels, more photons each', bin_hw=5),
          _v('tissue_p50', 'tissue probability 0.5', 'stricter tissue mask (default 0.2 is generous)', tissue_prob_extract=0.5)),
         ('footprint_valid_frac', 'valid_3d_frac', 'voxel_noise', 'kymo_noise')),
    Step('bad_volumes', '3. Bad volumes',
         'Whole volumes are dropped when the RFP image does not match its reference (poor registration, ZNCC), the '
         'global intensity jumps, most of the worm is out of view, or too many of its samples were flagged.',
         'Strict settings drop more volumes (more gaps) but remove motion artifacts; lenient settings keep volumes '
         'that may carry artifacts. Compare the dropped fraction with the motion-artifact numbers.',
         (DEFAULT,
          _v('frames_strict', 'strict', 'ZNCC outlier at 3 MAD, 20 % of planes, 25 % invalid samples',
             zncc_mad_k=3.0, frame_bad_z_frac=0.2, max_invalid_frac_t=0.25),
          _v('frames_lenient', 'lenient', 'ZNCC outlier at 6 MAD, 50 % of planes, 50 % invalid samples',
             zncc_mad_k=6.0, frame_bad_z_frac=0.5, max_invalid_frac_t=0.5),
          _v('frames_no_startup', 'keep the first seconds', 'no automatic drop of the first 3 s / early outliers',
             skip_start_s=0.0, startup_check_s=0.0)),
         ('bad_frame_frac', 'longest_bad_run_s', 'posture_coupling', 'fast_slow_noise_ratio')),
    Step('sample_flags', '4. Per-sample flags',
         'Single samples (one voxel in one volume) are removed when the static RFP jumps away from its own level, '
         'or when the image patch around the voxel is poorly registered in that volume.',
         'More flagging removes local misregistration (mostly at the nose during fast movement) at the cost of '
         'missing samples and, past a point, of whole voxels. "none" shows how much artifact the flags remove.',
         (DEFAULT,
          _v('flags_rfp_only', 'RFP flags only', 'no patch-registration flags', patch_zncc_floor=None),
          _v('flags_patch80', 'patch floor 0.80', 'patch flag only below ZNCC 0.80 (fewer flags)', patch_zncc_floor=0.80),
          _v('flags_patch95', 'patch floor 0.95', 'patch flag below ZNCC 0.95 (more flags)', patch_zncc_floor=0.95),
          _v('flags_z3', 'RFP jump at 3 sigma', 'more RFP flags', sample_z_k=3.0),
          _v('flags_z6', 'RFP jump at 6 sigma', 'fewer RFP flags', sample_z_k=6.0),
          _v('flags_none', 'no per-sample flags', 'nothing flagged per sample (voxel limits lifted too)',
             patch_zncc_floor=None, sample_z_k=1e6, rfp_slow_dev_max=1e6)),
         ('bad_sample_frac', 'footprint_valid_frac', 'posture_coupling', 'fast_slow_noise_ratio', 'null_std_over_floor')),
    Step('denominator', '5. Denominator (RFP used in the ratio)',
         'The ratio divides GFP by RFP. RFP is static, so its own photon noise only adds noise; smoothing the RFP '
         'fluctuation over neighbouring voxels removes that noise while keeping the frame-by-frame motion term.',
         'Smoothing should lower the noise without changing the response or the baseline. Too much smoothing lets a '
         'neighbour\'s motion leak in (higher posture coupling).',
         (DEFAULT,
          _v('den_smooth3', 'smoothed, 3 um', 'wider spatial smoothing of the RFP fluctuation', rfp_smooth_um=3.0),
          _v('den_sample', 'raw per-sample RFP', 'no smoothing: each sample divided by its own RFP', denominator='sample')),
         ('voxel_noise', 'kymo_noise', 'snr_median', 'posture_coupling')),
    Step('correction', '6. Motion correction (RFP regression)',
         'Removes what GFP and RFP share (motion, defocus, misregistration). "ratio" divides GFP by RFP sample by '
         'sample. The "regress" family instead fits the fast GFP fluctuations to RFP-derived regressors and '
         'subtracts the fit, then divides by the slow RFP: regress = the voxel\'s own RFP; regress_local = plus '
         'local registration quality and the global RFP; regress_rfp_modes = plus the top temporal modes of the '
         'whole-worm RFP. gfp_nuisance subtracts the same fit but never divides by the per-sample RFP.',
         'Good correction: low posture coupling and a quiet pre-encounter period WITHOUT shrinking the encounter '
         'response. Regressing too much (many modes, low high-pass) can remove real signal; too little leaves '
         'movement-locked stripes in the kymograph.',
         (DEFAULT,
          _v('corr_modes4', 'regress_rfp_modes, 4 modes', 'fewer shared RFP modes regressed out', rfp_modes_k=4),
          _v('corr_modes16', 'regress_rfp_modes, 16 modes', 'more shared RFP modes regressed out', rfp_modes_k=16),
          _v('corr_regress_local', 'regress_local', 'own RFP + patch ZNCC + global RFP (no shared modes)', correction='regress_local'),
          _v('corr_regress', 'regress', 'own RFP only', correction='regress'),
          _v('corr_ratio', 'ratio', 'GFP / RFP per sample (classic ratiometric)', correction='ratio'),
          _v('corr_ratio_static', 'ratio_static', 'GFP / static RFP level: no motion correction at all', correction='ratio_static'),
          _v('corr_gfp_nuisance', 'gfp_nuisance', 'regression only, no per-sample RFP in the denominator', correction='gfp_nuisance'),
          _v('corr_hp002', 'high-pass 0.02 Hz', 'regression also fits slower fluctuations (50 s)', regress_hp_hz=0.02),
          _v('corr_hp010', 'high-pass 0.10 Hz', 'regression fits only fluctuations faster than 10 s', regress_hp_hz=0.10)),
         ('posture_coupling', 'fast_slow_noise_ratio', 'pre_std', 'response', 'response_over_pre_std', 'null_std_over_floor')),
    Step('bleach', '7. Bleaching',
         'Both fluorophores fade over the recording. Dividing by RFP cancels shared fading; an exponential fit can '
         'additionally be removed from RFP, GFP or both.',
         'Uncorrected RFP bleaching makes the ratio creep up; a GFP fit can absorb a sustained real response. Check '
         'the slow trend of the global signal and whether the post-encounter level is changed.',
         (DEFAULT,
          _v('bleach_rfp', 'correct RFP', 'remove the fitted RFP decay', bleach='rfp'),
          _v('bleach_gfp', 'correct GFP', 'remove the fitted GFP decay', bleach='gfp'),
          _v('bleach_both', 'correct both', 'remove both fitted decays', bleach='both')),
         ('response', 'late_minus_early_post', 'pre_median', 'response_over_pre_std')),
    Step('filter', '8. Gap filling and low-pass filter',
         'Short gaps left by dropped volumes and flags are linearly filled, then a zero-phase low-pass removes '
         'noise faster than the sensor can respond.',
         'A lower cutoff is quieter but smears fast events; filling long gaps invents data. Compare noise with how '
         'sharp the encounter rise stays.',
         (DEFAULT,
          _v('lp_none', 'no low-pass', 'unfiltered signal', lowpass_hz=None),
          _v('lp_015', 'low-pass 0.15 Hz', 'stronger smoothing in time', lowpass_hz=0.15),
          _v('lp_060', 'low-pass 0.60 Hz', 'weaker smoothing in time', lowpass_hz=0.60),
          _v('fill_0', 'no gap filling', 'gaps are never filled', max_fill_s=0.0),
          _v('fill_6', 'fill gaps up to 6 s', 'longer gaps are interpolated', max_fill_s=6.0)),
         ('kymo_noise', 'voxel_noise', 'finite_frac', 'rise_time_s', 'response_over_pre_std')),
    Step('baseline', '9. Baseline (R0)',
         'dR/R0 compares the ratio with its baseline R0. R0 comes from the pre-encounter window (or a low percentile '
         'when there is no encounter), estimated per voxel, per smoothed map, or per neighbourhood group.',
         'Before the encounter dR/R0 should sit at 0 everywhere with little spread; a noisy per-voxel R0 gives '
         'extreme values in dim voxels. Compare the response size and how a few voxels dominate the variance. '
         'Careful: dR/R0 is divided by R0, so a larger R0 (percentile options) shrinks the signal AND the noise '
         'together. At this step the noise numbers in dR/R0 are not comparable between options; use the ratios '
         '(response / pre-encounter std, posture coupling) instead.',
         (DEFAULT,
          _v('base_level_all', 'group, whole-recording level', 'voxel level from every good frame (older default)',
             baseline_level_window='all'),
          _v('base_local', 'local', 'per-voxel R0, then spatially smoothed', baseline_space='local'),
          _v('base_voxel', 'voxel', 'per-voxel R0, no smoothing', baseline_space='voxel'),
          _v('base_pct10', 'percentile 10', '10th percentile of the whole recording instead of the pre-encounter window',
             baseline_source='percentile', baseline_percentile=10.0),
          _v('base_pct20', 'percentile 20', '20th percentile of the whole recording', baseline_source='percentile',
             baseline_percentile=20.0)),
         ('pre_median', 'pre_spread_voxels', 'response', 'top_voxel_variance_share', 'frac_negative_post')),
    Step('validity', '10. Voxel validity',
         'Decides which voxels are kept: artifact criteria (unstable RFP, too many flags, saturation, registration '
         'noise) and signal criteria (expected noise, SNR, coherence with neighbours, baseline level).',
         'Looser criteria keep more of the worm but add noisy voxels to every average; stricter ones shrink the '
         'usable region. Compare coverage (footprint, z-planes) against noise.',
         (DEFAULT,
          _v('valid_artifact_only', 'artifact criteria only', 'no noise / SNR / coherence / baseline-level exclusion',
             max_rel_noise=1e6, min_snr=None, min_coherence=None, min_R0_frac=None),
          _v('valid_noise07', 'noise cap 70 %', 'stricter expected-noise limit', max_rel_noise=0.7),
          _v('valid_noise15', 'noise cap 150 %', 'looser expected-noise limit', max_rel_noise=1.5),
          _v('valid_no_snr', 'no SNR floor', 'keep voxels whatever their SNR', min_snr=None),
          _v('valid_snr10', 'SNR floor 1.0', 'stricter SNR floor (default 0.6)', min_snr=1.0),
          _v('valid_no_coh', 'no coherence floor', 'keep voxels that do not co-vary with neighbours', min_coherence=None)),
         ('footprint_valid_frac', 'valid_3d_frac', 'ap_valid_frac', 'kymo_noise', 'snr_median', 'response_over_pre_std')),
    Step('projection', '11. Projection to 2-D / A-P',
         'How the 3-D voxels of the default run are collapsed to a 2-D map and an A-P profile: the mean of valid '
         'voxels, the maximum over z, or photon pooling (sum GFP and RFP over z before the ratio) with different '
         'voxel weights.',
         'Pooling fills holes in the map; weighting decides how much dim voxels count. Amplitudes differ between '
         'options because they average different voxels, so compare noise and coverage, not the size of the response.',
         (Variant('proj_voxel_mean', 'mean of valid voxels', {}, 'projection', 'the pipeline\'s primary A-P profile'),
          Variant('proj_zmax', 'maximum over z', {}, 'projection', 'z-MIP of valid voxels (biased upward by noise)'),
          Variant('proj_pooled_uniform', 'pooled, uniform', {}, 'projection', 'the pipeline\'s pooled product'),
          Variant('proj_pooled_snr', 'pooled, SNR-weighted', {}, 'projection', 'weight = GFP level / noise variance'),
          Variant('proj_pooled_cut2', 'pooled, drop noise > 200 %', {}, 'projection', 'hopeless voxels left out'),
          Variant('proj_pooled_valid', 'pooled, valid voxels only', {}, 'projection', 'pooling restricted to valid voxels'),
          Variant('proj_pooled_cover30', 'pooled, min cover 0.3', {'pooled_min_cover': 0.3}, 'projection',
                  'a column needs only 30 % of its voxels present in a volume'),
          Variant('proj_pooled_cover70', 'pooled, min cover 0.7', {'pooled_min_cover': 0.7}, 'projection',
                  'a column needs 70 % of its voxels present in a volume')),
         ('footprint_valid_frac', 'ap_valid_frac', 'kymo_noise', 'finite_frac', 'posture_coupling')),
)
CUSTOM = 'custom'
STEP_BY_KEY = {s.key: s for s in STEPS}


def all_variants(steps=None) -> list:
    """Unique variants of the given steps (default: all), default first."""
    out, seen = [], set()
    for s in STEPS:
        if steps and s.key not in steps:
            continue
        for v in s.variants:
            if v.name not in seen:
                seen.add(v.name)
                out.append(v)
    if DEFAULT.name not in seen:
        out.insert(0, DEFAULT)
    return out


def get(name: str) -> Variant:
    for v in all_variants():
        if v.name == name:
            return v
    raise KeyError(f'unknown audit variant {name!r}; known: {[v.name for v in all_variants()]}')


def params_for(out_dir: str, variant: Variant, extra: dict | None = None) -> PreprocParams:
    """The dataset's default parameters with the variant's overrides applied (and validated)."""
    from ..preproc.params import resolve_params
    ov = {**variant.overrides, **(extra or {})}
    return resolve_params(out_dir, ov)
