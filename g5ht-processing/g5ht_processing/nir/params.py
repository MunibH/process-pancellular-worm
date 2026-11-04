"""Imaging, instrument and analysis parameters of the NIR pipeline (saved to ``nir/nir_params.json``)."""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, fields

from ..common.paths import NIR_UNET_WEIGHTS


@dataclass
class Params:
    frames: int | list[int] | None = None  # frames to analyse (None = all)

    # --- imaging / instrument ---
    um_per_stage_unit: float = 0.1
    stage_unit_per_mm: int = 10000
    frame_rate: int = 20                  # Hz (camera)
    full_image_width: int = 968           # px
    full_image_height: int = 732          # px
    mm_per_px: float = 1 / 791
    um_per_px: float = (1 / 791) * 1000.0
    nidaq_sample_rate: float = 5000.0     # Hz
    control_nir_fps: float = 40.0
    save_nir_fps: float = 20.0            # saved NIR frame rate (fallback clock)

    # --- segmentation ---
    segmentation_weights: str = str(NIR_UNET_WEIGHTS)
    n_spline_points: int = 101
    batch_size: int = 32
    segmentation_threshold: float = 0.5
    keep_seg: bool = True
    keep_proba_seg: bool = False
    refine_seg_hyst: bool = False
    hyst_low: float = 0.005
    hyst_high: float = 0.5
    hyst_close_size: int = 10
    smooth_skeleton: bool = False
    savgol_window: int = 31
    savgol_polyorder: int = 3

    # --- sync ---
    max_trigger_mismatch: int = 30

    # --- locomotion (world = stage - image offset; facing grinder -> nose) ---
    half_window_s: float = 1.0            # central-difference half window (s) for velocity
    reversal_thresh: float = -0.01        # mm/s
    reversal_min_s: float = 1.0           # s a reversal must last
    min_feat_conf: float = 0.5            # DLC confidence below which a body point is ignored
    stage_max_gap_s: float = 1.0          # interpolate NaN gaps in the stage track up to this length (stage is logged
                                          #   slower than the 20 fps camera: ~39% of frames are NaN, median gap 0.1 s)
    feat_max_gap_s: float = 0.25          # interpolate low-confidence DLC dropouts up to this length

    # --- orientation check (DLC nose/grinder vs spline ends) ---
    orient_check: bool = True
    orient_margin_px: float = 15.0        # |d_head - d_tail| must exceed this for a vote
    orient_switch_penalty: float = 4.0    # Viterbi cost of a flip between consecutive frames (in vote units)

    # --- posture / curvature (Atanas, Kim et al. 2023) ---
    head_curv_dists_um: tuple = (0.0, 35.4, 61.9)
    spline_spacing_um: float = 8.85
    body_curv_n_angles: int = 31
    angular_vel_window_s: float = 15.0
    angular_vel_polyorder: int = 1

    # ---------------------------------------------------------------------------------
    @classmethod
    def from_json(cls, path) -> "Params":
        """Load ``nir_params.json``; unknown (legacy) keys are dropped with a warning."""
        with open(path) as f:
            d = json.load(f)
        known = {f.name for f in fields(cls)}
        extra = sorted(set(d) - known)
        if extra:
            warnings.warn(f"nir_params.json: ignoring legacy keys {extra}")
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    @property
    def center_px(self):
        """Frame centre (x, y) in pixels: the point the tracking stage keeps on the worm."""
        return (self.full_image_width / 2.0, self.full_image_height / 2.0)
