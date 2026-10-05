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

SCHEMA_VERSION = 2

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
}
# per-frame bad reasons (uint8 bitfield in ``bad_reason_t``)
FRAME_BAD = {
    'manual': 1 << 0,             # listed by the user (metadata.json / annotations.json)
    'zncc': 1 << 1,               # too many z-planes with outlying RFP ZNCC
    'intensity': 1 << 2,          # global RFP level far from its local running level
    'missing': 1 << 3,            # mostly out-of-FOV / empty frame
}


@dataclass
class PreprocParams:
    # ---------------------------------------------------------------- source / acquisition
    reg_type: str = 'registered_finetuned'   # <OUT_DIR>/<reg_type>.zarr
    gfp_chan: int = 0
    rfp_chan: int = 1
    fps: Optional[float] = None              # None -> zarr attr volume_rate_hz

    # ---------------------------------------------------------------- stage A: extract
    bin_hw: int = 3                          # in-plane block binning (0.36um px -> ~1.08um, isotropic)
    min_pix_per_bin: int = 3                 # fewer valid native pixels in a bin/frame -> NaN
    bg_percentile: float = 50.0              # background = this pct of non-zero off-worm pixels
    bg_dilate_px: int = 10                   # dilate the anatomical mask before taking "off-worm"
    bg_smooth_s: float = 10.0                # running-median smoothing of background traces
    tissue_prob_extract: float = 0.2         # generous GMM P(tissue) used to define bins in stage A
    sat_value: float = 4095.0                # >= this raw count counts as saturated
    ref_max_frames: int = 400                # frames (evenly strided) used for temporal-median refs

    # ---------------------------------------------------------------- stage B: frames
    zncc_mad_k: float = 4.0                  # transient (t,z) outlier: ZNCC < median - k*MAD
    chronic_zncc_floor: float = 0.5          # z-plane mean ZNCC below this -> chronic bad plane
    frame_bad_z_frac: float = 0.3            # frame bad if > this fraction of good planes flagged
    intensity_dev_max: float = 0.4           # bad frame if global RFP deviates > 40% from its local level
    missing_frac_max: float = 0.5            # frame bad if > this fraction of tissue bins missing

    # ---------------------------------------------------------------- stage B: voxels
    min_tissue_frac: float = 0.5             # bin must be >= this fraction tissue (stage-A mask)
    gmm_prob: Optional[float] = None         # extra binned-RFP GMM split (None: rely on the noise floor)
    max_rel_noise: float = 1.0               # max expected per-sample dR/R noise (noise model)
    rfp_excess_k: float = 4.0                # RFP excess-noise outlier: log(excess) > med + k*MAD
    sample_z_k: float = 5.0                  # per-sample RFP misregistration |z| threshold
    rfp_slow_dev_max: float = 0.3            # flag samples whose slow RFP level deviates > 30%
    rfp_slow_hz: float = 1 / 60.0            # cutoff defining the 'slow' RFP level
    max_bad_sample_frac: float = 0.2         # voxel excluded if more of its samples are flagged
    max_sat_frac: float = 0.01               # voxel excluded if more samples saturated
    min_finite_frac: float = 0.7             # voxel excluded if fewer finite samples
    keep_largest_component: bool = False     # True drops every disconnected piece but the largest
    min_component_voxels: int = 20           # despeckle: drop 3-D components smaller than this

    # ---------------------------------------------------------------- stage B: signal
    correction: str = 'ratio'                # 'ratio' | 'ratio_static' | 'regress'
    regress_hp_hz: float = 0.05              # 'regress': high-pass for the GFP-on-RFP artifact fit
    bleach: str = 'none'                     # 'none' | 'rfp' | 'gfp' | 'both'
    bleach_min_tau_s: float = 120.0          # bleach fit cannot be faster than this
    # baselines
    baseline_percentile: float = 10.0        # R0_pct = this pct of the (low-passed) ratio
    pre_encounter_guard_s: float = 30.0      # baseline ends this long before the encounter...
    min_guard_s: float = 5.0                 # ...shrinking down to this if needed
    min_baseline_s: float = 10.0             # minimum good baseline duration
    max_baseline_s: Optional[float] = None   # cap baseline length (None = everything before)
    min_baseline_sample_frac: float = 0.5    # voxel needs this fraction of window samples
    use_auto_encounter: bool = True          # use a confident data-inferred encounter if unlabeled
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
        if self.correction not in ('ratio', 'ratio_static', 'regress'):
            raise ValueError(f'correction must be ratio/ratio_static/regress, got {self.correction!r}')
        if self.bleach not in ('none', 'rfp', 'gfp', 'both'):
            raise ValueError(f'bleach must be none/rfp/gfp/both, got {self.bleach!r}')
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
    'bg_dilate_px', 'bg_smooth_s', 'tissue_prob_extract', 'sat_value', 'ref_max_frames')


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


def params_path(out_dir: str) -> str:
    return os.path.join(out_dir, 'preprocess', 'params.json')


def resolve_params(out_dir: Optional[str] = None, overrides: Optional[dict] = None) -> PreprocParams:
    """defaults -> <OUT_DIR>/preprocess/params.json -> overrides."""
    p = PreprocParams()
    if out_dir is not None and os.path.exists(params_path(out_dir)):
        with open(params_path(out_dir)) as f:
            p = PreprocParams.from_dict(json.load(f))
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
