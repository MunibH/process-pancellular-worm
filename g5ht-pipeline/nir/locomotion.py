"""Locomotion metrics (velocity along movement direction) for the NIR pipeline.

Pipeline
--------
1. Convert DLC features (pixels) → stage coordinates (mm).
2. GSTV-denoise the metacorpus and grinder positions.
3. Differentiate metacorpus → 2-D movement vector (mm/s).
4. Project onto facing direction (grinder → metacorpus) → signed velocity.
"""

from __future__ import annotations

import numpy as np

from nir.params import Params
import nir.nir_utils as nru
import nir.filters as filters

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _features_to_stage_mm(rez: dict, p: Params, h5_path: str) -> np.ndarray:
    """Convert DLC pixel features to stage coordinates in mm.

    Returns
    -------
    feat_mm : (n_frames, 3, 2) — [nose, metacorpus, grinder] × (x, y), in mm.
    """
    pos_stage = rez['pos_stage_mm']  # (n_frames, 2)

    # rez['pos_feature']: (n_frames, [x,y,conf], [nose,metacorpus,grinder])
    # drop conf, transpose → (n_frames, 3, 2)
    feat_px = rez['pos_feature'][:, 0:2, :].transpose(0, 2, 1)  # (n_frames, 3, 2)

    # Frame center in pixels
    img = nru.load_img_nir(h5_path, frames=0)
    H, W = img.shape[0], img.shape[1]
    center_frame_px = np.array([W / 2, H / 2])

    feat_mm = nru.feat_to_stage(feat_px, pos_stage,
                                center_frame_px, p.mm_per_px)  # (n_frames, 3, 2)
    return feat_mm


def _smooth_position(pos_mm: np.ndarray, p: Params) -> np.ndarray:
    """GSTV-denoise to remove tracking jitter."""
    return filters.gstv_nd(pos_mm, k=p.gstv_k, lam=p.gstv_lam)  # (n_frames, 2)


def _facing_direction(pos_metacorpus: np.ndarray,
                      pos_grinder: np.ndarray,
                      eps: float = 1e-6):
    """Unit vector from grinder → metacorpus (the animal's facing direction).

    Returns
    -------
    facing_unit : (n_frames, 2), NaN where grinder ≈ metacorpus.
    valid       : (n_frames,) bool mask of reliable frames.
    """
    facing_vec  = pos_metacorpus - pos_grinder                     # (n_frames, 2)
    facing_norm = np.linalg.norm(facing_vec, axis=1, keepdims=True)  # (n_frames, 1)

    # detection failure → grinder & metacorpus nearly coincident → unreliable
    valid       = (facing_norm > eps).squeeze()                    # (n_frames,)
    facing_unit = np.full_like(facing_vec, np.nan)                 # (n_frames, 2)
    facing_unit[valid] = facing_vec[valid] / facing_norm[valid]
    return facing_unit, valid


def _signed_velocity(pos_metacorpus: np.ndarray,
                     facing_unit: np.ndarray,
                     valid: np.ndarray,
                     dt: float) -> np.ndarray:
    """Differentiate metacorpus and project onto facing direction.

    Returns
    -------
    velocity : (n_frames,) signed speed along body axis, mm/s.
               > 0 forward, < 0 backward, NaN where facing is unreliable.
    """
    # central differences interior, one-sided at ends → keeps length
    vel = np.gradient(pos_metacorpus, dt, axis=0)                  # (n_frames, 2)

    # Signed projection v · f̂ (per frame).
    # Negate: image y-axis (↓) is inverted relative to stage y-axis (↑),
    # which flips the sign of the projection.
    # NOTE: sign convention verified empirically, not entirely sure if it's always consistent
    velocity = -np.einsum('ij,ij->i', vel, facing_unit)           # (n_frames,)
    velocity[~valid] = np.nan
    return velocity


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_locomotion(rez: dict, p: Params, h5_path: str,
                       verbose: bool = True) -> dict:
    """Compute per-frame locomotion metrics in world coordinates (mm, mm/s).

    Parameters
    ----------
    rez : dict from `process_frames` (+ orientation). Must contain
          'pos_stage_mm' (n_frames, 2) and
          'pos_feature'  (n_frames, [x,y,conf], [nose,metacorpus,grinder]).
    p : Params. Uses `mm_per_px`, `save_nir_fps`, `gstv_k`, `gstv_lam`.
    h5_path : path to the NIR h5 (used to read frame dimensions for centering).
    verbose : print warnings.

    Returns
    -------
    dict of per-frame arrays (length = n_frames):
        'pos_nose_mm'          : (n_frames, 2)
        'pos_metacorpus_mm'    : (n_frames, 2)   raw stage coords
        'pos_grinder_mm'       : (n_frames, 2)   raw stage coords
        'pos_metacorpus_smooth': (n_frames, 2)   GSTV-denoised
        'pos_grinder_smooth'   : (n_frames, 2)   GSTV-denoised
        'facing_unit'          : (n_frames, 2)   grinder → metacorpus, unit
        'velocity'             : (n_frames,)     signed speed, mm/s
        'valid'                : (n_frames,)     bool reliability mask of facing direction
        'feat_conf'            : (n_frames,3)    DLC feature confidence
        'feat_key'             : (feature in columns of feat_conf)
    """
    # 1. Features → stage coordinates (mm)
    feat_mm = _features_to_stage_mm(rez, p, h5_path)   # (n_frames, 3, 2)
    if p.frames is None:
        frames2use = np.arange(feat_mm.shape[0])
    else: 
        frames2use = p.frames
    pos_nose_mm       = feat_mm[frames2use, 0, :]
    pos_metacorpus_mm = feat_mm[frames2use, 1, :]
    pos_grinder_mm    = feat_mm[frames2use, 2, :]

    # feature confidence outputted by DLC model
    feat_conf = rez['pos_feature'][:, 2, :]  # (n_frames, 3)
    feat_conf_col0 = 'nose'
    feat_conf_col1 = 'metacorpus'
    feat_conf_col2 = 'grinder'

    # 2. GSTV denoise
    pos_metacorpus_smooth = _smooth_position(pos_metacorpus_mm, p)
    pos_grinder_smooth    = _smooth_position(pos_grinder_mm, p)

    # 3. Facing direction (grinder → metacorpus)
    facing_unit, valid = _facing_direction(pos_metacorpus_smooth,
                                           pos_grinder_smooth)

    # 4. Signed velocity along body axis
    dt = 1.0 / p.save_nir_fps                          # s/frame
    velocity = _signed_velocity(pos_metacorpus_smooth,
                                facing_unit, valid, dt)
    
    # 5. Reversals — negative velocity for ≥10 consecutive frames (0.5 sec)
    reversal_length = p.reversal_length_frames  # frames
    is_neg = (velocity < 0).astype(int)  # NaNs → False → 0
    kernel = np.ones(reversal_length, dtype=int)
    window_sum = np.convolve(is_neg, kernel, mode='same')
    reversal_mask = window_sum >= reversal_length
    

    if verbose:
        n_bad = int((~valid).sum())
        if n_bad:
            print(f"[locomotion] {n_bad}/{len(valid)} frames "
                  f"({100 * n_bad / len(valid):.1f}%) had unreliable "
                  f"facing direction (grinder ≈ metacorpus) → velocity=NaN")

    return {
        'pos_nose_mm':            pos_nose_mm,
        'pos_metacorpus_mm':      pos_metacorpus_mm,
        'pos_grinder_mm':         pos_grinder_mm,
        'pos_metacorpus_smooth':  pos_metacorpus_smooth,
        'pos_grinder_smooth':     pos_grinder_smooth,
        'facing_unit':            facing_unit,
        'velocity':               velocity,
        'valid':                  valid,
        'reversal_mask':          reversal_mask,
        'feat_conf':              feat_conf,
        'feat_conf_col0':         feat_conf_col0,
        'feat_conf_col1':         feat_conf_col1,
        'feat_conf_col2':         feat_conf_col2
    }