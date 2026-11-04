# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/preprocess_tools/params.py
# Verbatim legacy code; reads v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Configuration for the reliability-aware preprocessing pipeline: PreprocConfig (reused from
preprocess_methods.py) plus a new ReliabilityConfig, saved/loaded together as one JSON file
(mirrors voluseg's step0 parameters.json)."""
import json
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from preprocess_methods import PreprocConfig


@dataclass
class ReliabilityConfig:
    # chronic bad z-plane detection: mean ZNCC over time per z, and fraction of frames below floor
    chronic_mean_floor: float = 0.5
    chronic_frac_thresh: float = 0.3
    chronic_frame_floor: float = 0.5

    # transient bad (frame, z) detection: robust per-z MAD outlier test on ZNCC(t, z)
    transient_mad_k: float = 4.0

    # per-voxel RFP reliability: temporal high-frequency-residual CV, flagged above this percentile
    voxel_lowpass_cutoff_hz: Optional[float] = 0.1
    voxel_reliability_pct: float = 90.0

    # post-ratio per-voxel reliability: SNR (preprocess_methods.compute_snr_map) of the FINAL
    # dRR0/dRR0_filtered signal. Catches voxels whose output is noise-dominated regardless of
    # cause (e.g. registration jitter amplified at high-intensity-gradient edges) even when the
    # pre-ratio RFP channel alone looked fine. Reuses the same threshold convention as
    # preprocess_methods.qc_report's snr_thresh. None disables this refinement pass.
    snr_reliability_thresh: Optional[float] = 2.0

    # z-slice reference used for ZNCC comparison; None -> reuse PreprocConfig.ref_method
    ref_method: Optional[str] = None


def _json_safe(obj):
    """Recursively convert numpy types/arrays to plain JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save_pipeline_config(cfg: PreprocConfig, rel_cfg: ReliabilityConfig, out_path: str):
    """Save both configs as one JSON file (voluseg-style parameters.json)."""
    payload = {'preproc': _json_safe(asdict(cfg)), 'reliability': _json_safe(asdict(rel_cfg))}
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    return out_path


def load_pipeline_config(path: str):
    """Reload (PreprocConfig, ReliabilityConfig) previously written by save_pipeline_config."""
    with open(path) as f:
        payload = json.load(f)
    cfg = PreprocConfig(**payload['preproc'])
    rel_cfg = ReliabilityConfig(**payload['reliability'])
    return cfg, rel_cfg
