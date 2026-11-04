# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/preprocess_tools/io.py
# Verbatim legacy code; reads v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Save/load the final ReliableProcessedRecording (cleaned time series + mask + reliability
provenance) to/from zarr, modeled on preprocess_methods.save_processed/load_processed."""
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import zarr

from preprocess_methods import PreprocConfig


@dataclass
class ReliableProcessedRecording:
    """Like preprocess_methods.ProcessedRecording, plus registration-reliability QC provenance
    (see preprocess_tools.reliability). gfp/rfp default to None since they aren't persisted
    (only the derived ratio/dRR0/dRR0_filtered are, to keep the output zarr a manageable size)."""
    ratio: np.ndarray
    dRR0: np.ndarray
    dRR0_filtered: np.ndarray
    valid_mask: np.ndarray
    cfg: PreprocConfig
    gfp: Optional[np.ndarray] = None
    rfp: Optional[np.ndarray] = None
    rfp_ref: Optional[np.ndarray] = None
    snr_map: Optional[np.ndarray] = None
    bad_z: Optional[np.ndarray] = None              # (Z,) chronic-bad z-planes excluded from mask
    bad_tz: Optional[np.ndarray] = None              # (T,Z) transient bad frames (interpolated)
    zncc_tz: Optional[np.ndarray] = None             # (T,Z) per-(frame,z) RFP ZNCC vs reference
    reliability_map: Optional[np.ndarray] = None     # (Z,H,W) per-voxel RFP temporal-CV
    n_interpolated: Optional[np.ndarray] = None      # (Z,) count of interpolated frames per z
    valid_mask_pre_snr: Optional[np.ndarray] = None  # (Z,H,W) mask before the post-ratio SNR cut


_SAVED_ARRAY_FIELDS = ('ratio', 'dRR0', 'dRR0_filtered', 'valid_mask', 'rfp_ref', 'snr_map',
                        'bad_z', 'bad_tz', 'zncc_tz', 'reliability_map', 'n_interpolated',
                        'valid_mask_pre_snr')


def save_reliable_processed(proc: ReliableProcessedRecording, out_path: str):
    """Persist results + config + reliability provenance to a new zarr."""
    root = zarr.open(out_path, mode='w')
    for key in _SAVED_ARRAY_FIELDS:
        val = getattr(proc, key)
        if val is not None:
            root[key] = np.asarray(val)
    for k, v in asdict(proc.cfg).items():
        if v is not None and not isinstance(v, np.ndarray):
            root.attrs[k] = v
    return out_path


def load_reliable_processed(path: str) -> ReliableProcessedRecording:
    """Reload a ReliableProcessedRecording previously written by save_reliable_processed."""
    root = zarr.open(path, mode='r')
    cfg_fields = {f: root.attrs[f] for f in PreprocConfig.__dataclass_fields__ if f in root.attrs}
    cfg = PreprocConfig(**cfg_fields)

    def _get(key):
        return np.asarray(root[key]) if key in root else None

    valid_mask_pre_snr = _get('valid_mask_pre_snr')

    return ReliableProcessedRecording(
        ratio=_get('ratio'), dRR0=_get('dRR0'), dRR0_filtered=_get('dRR0_filtered'),
        valid_mask=_get('valid_mask') > 0, cfg=cfg,
        rfp_ref=_get('rfp_ref'), snr_map=_get('snr_map'),
        bad_z=_get('bad_z'), bad_tz=_get('bad_tz'), zncc_tz=_get('zncc_tz'),
        reliability_map=_get('reliability_map'), n_interpolated=_get('n_interpolated'),
        valid_mask_pre_snr=valid_mask_pre_snr > 0 if valid_mask_pre_snr is not None else None,
    )
