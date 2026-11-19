"""All tunable parameters of the two-stage preprocessing pipeline, in one dataclass.

Parameters are grouped by stage. ``EXTRACT_FIELDS`` are the ones that change the stage-A cache
(``preprocess/extract.zarr``); changing any of them requires re-running ``extract`` (heavy, Slurm).
Every other field only affects stage B (``signal``), which re-runs in minutes from the cache.

Resolution order for a dataset: dataclass defaults -> ``<OUT_DIR>/preprocess/params.json``
(per-dataset overrides, e.g. saved from the Studio app) -> explicit overrides (CLI ``--set k=v``).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Optional, Tuple

SCHEMA_VERSION = 2          # major: array layout / semantics; loaders accept any 2.x
SCHEMA_MINOR = 2            # 2.2 (2026-11-12): rows == acquisition volumes (dropped volumes are NaN rows,
                            #   ``volume_dropped``), ``ap_valid``, photon-pooled 2-D product (``pooled_*``)
                            # 2.1 (2026-11): beh_speed = NIR speed (not |velocity|), beh_velocity from the
                            #   corrected world position (stage - offset), new beh_reversal

# bit flags for PreprocParams/outputs -------------------------------------------------------
# per-voxel exclusion reasons (uint16 bitfield in ``exclude_reason``); 0 == valid voxel
EXCL = {
    'outside_tissue': 1 << 0,     # bin mostly outside the anatomical/tissue mask
    'low_expression': 1 << 1,     # RFP below the GMM tissue/background split
    'noisy': 1 << 2,              # expected per-sample dR/R noise above max_rel_noise
    'rfp_unstable': 1 << 3,       # RFP fluctuates far more than its noise model (misregistration)
    'bad_samples': 1 << 4,        # too many per-sample RFP misregistration flags
    'saturated': 1 << 5,          # sensor saturation
    'low_finite': 1 << 6,         # too few finite samples left
    'no_baseline': 1 << 7,        # not enough good samples in the baseline window
    'bad_zplane': 1 << 8,         # whole z-plane chronically mis-registered
    'small_component': 1 << 9,    # removed by connected-component cleanup
    'low_baseline': 1 << 10,      # regional R0 far below its z-plane level (dR/R0 ill-conditioned)
    'incoherent': 1 << 11,        # no reproducible co-variation with its spatial surroundings (noise-only)
    'low_snr': 1 << 12,           # low-passed variance barely above the high-frequency noise floor
    'reg_noisy': 1 << 13,         # registration noise: RFP noise >> model, or most fast GFP variance is nuisance
}
# per-frame bad reasons (uint8 bitfield in ``bad_reason_t``)
FRAME_BAD = {
    'manual': 1 << 0,             # listed by the user (metadata.json / annotations.json)
    'zncc': 1 << 1,               # too many z-planes with outlying RFP ZNCC
    'intensity': 1 << 2,          # global RFP level far from its local running level
    'missing': 1 << 3,            # mostly out-of-FOV / empty frame (or too many invalid samples)
    'startup': 1 << 4,            # first seconds of the recording / laser-shutter transient
}
# per-sample flag bits (uint8 bitfield in ``bad_sample``); 0 == usable sample
BAD_SAMPLE = {
    'rfp_fast': 1 << 0,           # RFP jumps far from its slow level (sudden local misregistration)
    'rfp_slow': 1 << 1,           # RFP slow level far from the voxel's own level (sustained displacement)
    'patch': 1 << 2,              # the voxel's image patch is poorly registered (local ZNCC)
}


@dataclass
class PreprocParams:
    # ---------------------------------------------------------------- source / acquisition
    reg_type: str = 'registered_finetuned'   # <OUT_DIR>/<reg_type>.zarr
    dataset_kind: str = 'auto'               # 'auto' (from the OUT_DIR name: gfprfp/eftgfp -> control) | 'sensor' |
                                             #   'gfp_control' (no sensor: percentile (median) baseline, control QC)
    gfp_chan: int = 0
    rfp_chan: int = 1
    fps: Optional[float] = None              # None -> zarr attr volume_rate_hz

    # ---------------------------------------------------------------- stage A: extract
    bin_hw: int = 3                          # in-plane block binning (0.36um px -> ~1.08um, isotropic)
    min_pix_per_bin: int = 3                 # fewer valid native pixels in a bin/frame -> NaN
    bg_percentile: float = 50.0              # background = this pct of non-zero off-worm pixels (bg_stat='percentile')
    bg_dilate_px: int = 10                   # 'global' mode: dilate the anatomical mask before taking "off-worm"
    bg_smooth_s: float = 10.0                # running-median smoothing of background traces
    bg_stat: str = 'trimmed_mean'            # 'trimmed_mean' (10-90%; no integer-median bias) | 'percentile'
    bg_mode: str = 'ap'                      # 'ap': background as a function of x (A-P) from an annulus next to
                                             #   the tissue (haze gradient, changes over time) | 'global' scalar
    bg_inner_px: int = 3                     # 'ap' annulus: from this far outside the anatomical mask ...
    bg_outer_px: int = 20                    # ... to this far
    bg_column_px: int = 30                   # width (px) of the x-columns of the A-P background profile
    patch_px: int = 48                       # local registration QC: patch size (native px) ...
    patch_step_px: int = 24                  # ... and step (overlapping patches)
    tissue_prob_extract: float = 0.2         # generous GMM P(tissue) used to define bins in stage A
    sat_value: float = 4095.0                # >= this raw count counts as saturated
    ref_max_frames: int = 400                # frames (evenly strided) used for temporal-median refs

    # ---------------------------------------------------------------- stage B: frames
    zncc_mad_k: float = 4.0                  # transient (t,z) outlier: ZNCC < median - k*MAD
    chronic_zncc_floor: float = 0.5          # z-plane mean ZNCC below this -> chronic bad plane
    frame_bad_z_frac: float = 0.3            # frame bad if > this fraction of good planes flagged
    intensity_dev_max: float = 0.4           # bad frame if global RFP deviates > 40% from its local level
    missing_frac_max: float = 0.5            # frame bad if > this fraction of tissue bins missing
    max_invalid_frac_t: float = 0.35         # frame bad if > this fraction of candidate voxels is NaN after
                                             #   per-sample flags (catches frames next to bad runs)
    skip_start_s: float = 3.0                # first seconds always bad (laser/shutter settling)
    startup_check_s: float = 10.0            # ... and early frames whose global GFP/RFP is an outlier
    startup_mad_k: float = 4.0               #   (> this many MADs from frames 10-60 s) are bad too

    # ---------------------------------------------------------------- stage B: voxels
    min_tissue_frac: float = 0.5             # bin must be >= this fraction tissue (stage-A mask)
    gmm_prob: Optional[float] = None         # extra binned-RFP GMM split (None: rely on the noise floor)
    max_rel_noise: float = 1.0               # max expected per-sample dR/R noise (noise model)
    rfp_excess_k: float = 4.0                # RFP excess-noise outlier: log(excess) > med + k*MAD
    rfp_excess_max: Optional[float] = 1.5    # 'reg_noisy': measured RFP noise > this x the model (None disables)
    max_nuisance_frac: Optional[float] = 0.5 # 'reg_noisy': > this fraction of fast GFP variance is nuisance
                                             #   (regress_local / regress_rfp_modes only)
    sample_z_k: float = 4.0                  # per-sample RFP misregistration |z| threshold (vs measured noise)
    patch_zncc_floor: Optional[float] = 0.90 # sample bad if its patch ZNCC is below BOTH this (None disables
    patch_zncc_mad_k: float = 4.0            #   patch flags) AND patch median - k x (upper-tail MAD: the clean
                                             #   side, so a long misregistered stretch cannot inflate its own
                                             #   threshold). I.e. threshold = min(floor, median - k MAD): a
                                             #   sample at or above the floor is never flagged.
    max_patch_bad_frac: float = 0.5          # voxel excluded if more of its samples are patch-flagged
    rfp_slow_dev_max: float = 0.3            # flag samples whose slow RFP level deviates > 30%
    rfp_slow_hz: float = 1 / 60.0            # cutoff defining the 'slow' RFP level
    max_bad_sample_frac: float = 0.2         # voxel excluded if more of its samples are flagged
    max_sat_frac: float = 0.01               # voxel excluded if more samples saturated
    min_finite_frac: float = 0.7             # voxel excluded if fewer finite samples
    keep_largest_component: bool = False     # True drops every disconnected piece but the largest
    min_component_voxels: int = 20           # despeckle: drop 3-D components smaller than this
    # informative-voxel criteria (signal-based; None disables each)
    min_R0_frac: Optional[float] = 0.25      # exclude if R0 < this x median R0 of its z-plane ('low_baseline')
    min_coherence: Optional[float] = 0.15    # hard floor on local coherence r ('incoherent'); the null95 also applies
    coherence_ring: Tuple[int, int] = (2, 1) # (outer, inner) Chebyshev ring of neighbours for the coherence map
    coherence_null_draws: int = 20           # circular-shift null draws per z-plane (recorded in meta; 0 = skip)
    coherence_use_null: bool = False         # also threshold at the null's 95th pct (inflated by slow/periodic
                                             #   signals shared across voxels, so off by default)
    min_snr: Optional[float] = 0.6           # exclude if snr_map < this ('low_snr'; white noise gives ~0.47)
    null_roi: str = 'procorpus'              # negative-control region (no 5-HT release sites) from roi.tif ...
    null_ref_roi: str = 'metacorpus'         # ... plus tissue anterior of this ROI's edge; QC gate only

    # ---------------------------------------------------------------- stage B: signal
    correction: str = 'regress_rfp_modes'    # 'ratio' | 'ratio_static' | 'regress' | 'regress_local' |
                                             #   'regress_rfp_modes' (regress_local + the top temporal modes of
                                             #   the whole-worm RFP as shared nuisance regressors). Benchmarks on a
                                             #   GFP control (2026-10-06/07): lowest residual and posture coupling,
                                             #   sensor response kept within 1%.
    rfp_modes_k: int = 8                     # number of RFP temporal modes ('regress_rfp_modes')
    regress_hp_hz: float = 0.05              # 'regress*': high-pass for the GFP-on-nuisance fits
    denominator: str = 'smooth'              # 'sample' (raw per-sample RFP) | 'smooth': the RELATIVE RFP
                                             #   fluctuation R/R_ref (flagged samples removed) is smoothed with a
                                             #   3-D Gaussian per frame and multiplied back by the voxel's own
                                             #   level. RFP is static, so this removes its shot noise from the
                                             #   ratio while keeping each voxel's expression and the frame-wise
                                             #   motion/intensity term.
    rfp_smooth_um: float = 1.5               # sigma of that Gaussian
    bleach: str = 'none'                     # 'none' | 'rfp' | 'gfp' | 'both'. 'rfp' removes the slow rise the
                                             #   bleaching RFP denominator adds to the ratio (worm001: 11%) but
                                             #   leaves GFP bleaching in; a GFP fit can absorb sustained 5-HT.
    bleach_min_tau_s: float = 120.0          # bleach fit cannot be faster than this
    # baselines
    baseline_space: str = 'group'            # 'voxel' (per-voxel R0) | 'local' (per-voxel R0 map smoothed over
                                             #   neighbours) | 'group' (the percentile is taken on the spatially
                                             #   pooled, dimensionless ratio and scaled by each voxel's own level,
                                             #   then the map is smoothed: a low percentile of a noisy per-voxel
                                             #   trace is biased low by ~1.3 sigma, 45% on the GFP control)
    baseline_smooth_um: float = 2.0          # sigma of the R0-map Gaussian for 'local' / 'group'
    baseline_group_um: float = 4.0           # in-plane pooling sigma for 'group'
    baseline_source: str = 'auto'            # 'auto' (pre-encounter window when available) | 'pre' | 'percentile'
    baseline_percentile: float = 10.0        # R0_pct = this pct of the (low-passed) ratio (controls: 50)
    pre_encounter_guard_s: float = 30.0      # baseline ends this long before the encounter...
    min_guard_s: float = 5.0                 # ...shrinking down to this if needed
    min_baseline_s: float = 10.0             # minimum good baseline duration
    max_baseline_s: Optional[float] = None   # cap baseline length (None = everything before)
    min_baseline_sample_frac: float = 0.5    # voxel needs this fraction of window samples
    use_auto_encounter: bool = True          # use a confident data-inferred encounter if unlabeled
    baseline_level_window: str = 'pre'       # 'group' baseline: frames defining each voxel's own level. 'pre' =
                                             #   the pre-encounter window (falls back to 'all' without one); 'all' =
                                             #   every good frame, which scales R0 by the voxel's whole-recording
                                             #   level and so compresses voxels that respond more than their 4 um
                                             #   neighbourhood (worm001, 2026-11-12: top-10% responders 3.01 -> 3.57
                                             #   with 'pre', bottom half and the null region unchanged, noise +3.5%)
    # photon-pooled 2-D product and valid A-P extent
    pooled_min_cover: float = 0.5            # pooled column NaN in a frame if its present voxels carry less
                                             #   than this fraction of the column's reference RFP
    pooled_min_voxels: int = 3               # pooled column needs at least this many pool voxels
    ap_min_voxels: int = 5                   # A-P column needs this many valid voxels (kymo_ap_t, ap_valid)
    ap_min_finite_frac: float = 0.8          # ... and a value in this fraction of good frames to be 'valid'
    # gaps / filtering
    max_fill_s: float = 3.0                  # linearly fill NaN gaps up to this long
    lowpass_hz: Optional[float] = 0.3        # zero-phase Butterworth cutoff (None = no filtering)
    lowpass_order: int = 4
    # encounter inference
    enc_tolerance_s: float = 15.0            # estimates agreeing within this -> confident
    enc_smooth_s: float = 5.0
    enc_min_segment_s: float = 10.0

    # ---------------------------------------------------------------- run
    save_figures: bool = True

    # ---------------------------------------------------------------- helpers
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def from_dict(cls, d: dict) -> 'PreprocParams':
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            print(f'[params] ignoring unknown keys: {sorted(unknown)}')
        return cls(**{k: v for k, v in d.items() if k in known})

    def update(self, **kw) -> 'PreprocParams':
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(f'unknown parameter {k!r}')
            setattr(self, k, v)
        self.validate()
        return self

    def validate(self) -> None:
        if self.correction not in ('ratio', 'ratio_static', 'regress', 'regress_local', 'regress_rfp_modes', 'gfp_nuisance'):
            raise ValueError(f'correction must be ratio/ratio_static/regress/regress_local/regress_rfp_modes/gfp_nuisance, got {self.correction!r}')
        if self.bg_mode not in ('ap', 'global'):
            raise ValueError(f'bg_mode must be ap/global, got {self.bg_mode!r}')
        if self.bg_stat not in ('trimmed_mean', 'percentile'):
            raise ValueError(f'bg_stat must be trimmed_mean/percentile, got {self.bg_stat!r}')
        if self.bleach not in ('none', 'rfp', 'gfp', 'both'):
            raise ValueError(f'bleach must be none/rfp/gfp/both, got {self.bleach!r}')
        if self.denominator not in ('sample', 'smooth'):
            raise ValueError(f'denominator must be sample/smooth, got {self.denominator!r}')
        if self.baseline_space not in ('voxel', 'local', 'group'):
            raise ValueError(f'baseline_space must be voxel/local/group, got {self.baseline_space!r}')
        if self.baseline_source not in ('auto', 'pre', 'percentile'):
            raise ValueError(f'baseline_source must be auto/pre/percentile, got {self.baseline_source!r}')
        if self.baseline_level_window not in ('all', 'pre'):
            raise ValueError(f'baseline_level_window must be all/pre, got {self.baseline_level_window!r}')
        if self.dataset_kind not in ('auto', 'sensor', 'gfp_control'):
            raise ValueError(f'dataset_kind must be auto/sensor/gfp_control, got {self.dataset_kind!r}')
        if self.bin_hw < 1:
            raise ValueError('bin_hw must be >= 1')

    def extract_hash(self) -> str:
        """Hash of the stage-A fields; the extract cache is reused only if it matches."""
        d = {k: getattr(self, k) for k in EXTRACT_FIELDS}
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def diff(self, other: Optional['PreprocParams'] = None) -> dict:
        """{field: value} for fields that differ from ``other`` (default: the defaults)."""
        other = other or PreprocParams()
        return {f.name: getattr(self, f.name) for f in fields(self)
                if getattr(self, f.name) != getattr(other, f.name)}


EXTRACT_FIELDS: Tuple[str, ...] = (
    'reg_type', 'gfp_chan', 'rfp_chan', 'bin_hw', 'min_pix_per_bin', 'bg_percentile',
    'bg_dilate_px', 'bg_smooth_s', 'bg_stat', 'bg_mode', 'bg_inner_px', 'bg_outer_px', 'bg_column_px',
    'patch_px', 'patch_step_px', 'tissue_prob_extract', 'sat_value', 'ref_max_frames')


def parse_value(text: str):
    """Parse a CLI/GUI string into a Python value (number, bool, None, tuple, or str)."""
    t = text.strip()
    if t.lower() in ('none', 'null'):
        return None
    if t.lower() in ('true', 'false'):
        return t.lower() == 'true'
    try:
        return ast.literal_eval(t)
    except (ValueError, SyntaxError):
        return t


def parse_field(name: str, text) -> object:
    """Parse a string for a given PreprocParams field (string-typed fields stay strings)."""
    if text is None:
        return None
    default = getattr(PreprocParams(), name)
    if isinstance(default, str):
        return str(text).strip()
    return parse_value(str(text))


def parse_overrides(items) -> dict:
    """['k=v', ...] -> {k: parsed v} (type-aware: e.g. bleach=none stays the string 'none')."""
    out = {}
    for it in items or []:
        if '=' not in it:
            raise ValueError(f'override must look like key=value, got {it!r}')
        k, v = it.split('=', 1)
        k = k.strip()
        if not hasattr(PreprocParams(), k):
            raise KeyError(f'unknown parameter {k!r}')
        out[k] = parse_field(k, v)
    return out


def output_tag() -> str:
    """Suffix of the preprocess/dimred output folders (env ``G5HT_TAG``; '' = default). Used to run an
    alternative registration (e.g. ``reg_type='registered_elastix'`` with tag ``elastix``) into
    ``preprocess_elastix/`` and ``dimred_elastix/`` without touching the default outputs."""
    t = os.environ.get('G5HT_TAG', '').strip().strip('_')
    return f'_{t}' if t else ''


def params_path(out_dir: str) -> str:
    return os.path.join(out_dir, 'preprocess' + output_tag(), 'params.json')


CONTROL_TOKENS = ('gfprfp', 'eftgfp')


def infer_dataset_kind(out_dir: str) -> str:
    name = os.path.basename(os.path.abspath(out_dir).rstrip('/')).lower()
    return 'gfp_control' if any(t in name for t in CONTROL_TOKENS) else 'sensor'


def resolve_params(out_dir: Optional[str] = None, overrides: Optional[dict] = None) -> PreprocParams:
    """defaults -> <OUT_DIR>/preprocess/params.json -> overrides."""
    p = PreprocParams()
    if out_dir is not None and os.path.exists(params_path(out_dir)):
        with open(params_path(out_dir)) as f:
            p = PreprocParams.from_dict(json.load(f))
    if p.dataset_kind == 'auto' and out_dir is not None:
        p.dataset_kind = infer_dataset_kind(out_dir)
    if p.dataset_kind == 'gfp_control':
        # no sensor: there is no resting level below the median, and no pre-encounter window; only fields
        # still at their defaults are changed, so params.json / --set win
        # ... and the informative-voxel criteria assume a signal: on a control they would select noise
        d = PreprocParams()
        for k, v in (('baseline_source', 'percentile'), ('baseline_percentile', 50.0),
                     ('min_coherence', None), ('min_snr', None)):
            if getattr(p, k) == getattr(d, k):
                setattr(p, k, v)
    if overrides:
        p.update(**overrides)
    p.validate()
    return p


def save_dataset_params(out_dir: str, p: PreprocParams) -> str:
    """Persist only the non-default fields as the dataset's params.json."""
    path = params_path(out_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(p.diff(), f, indent=2)
    return path
