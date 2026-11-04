# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/params.py
# Verbatim legacy code; reads nir_rez.h5 (format 1; velocity sign bug, see g5ht-processing GUIDE Appendix A). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
# params.py  (UPDATED)
"""Analysis parameters for the NIR pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# NIR U-Net weights live in the sibling g5ht-pipeline/segment, resolved relative to this file.
_SEGMENT_DIR = Path(__file__).resolve().parents[2] / 'g5ht-pipeline' / 'segment'


@dataclass
class Params:
    """Imaging, instrument, and analysis parameters.

    Attributes mirror the variables defined at the top of the R script.
    """

    frames: int | list[int] | None = None  # frames to analyze (None -> process all frames)

    # --- Imaging / instrument parameters ---
    um_per_stage_unit: float = 0.1  # microns per stage unit
    stage_unit_per_mm: int = 10000  # stage unit / mm
    frame_rate: int = 20            # Hz
    full_image_width: int = 968     # pixels
    full_image_height: int = 732    # pixels
    mm_per_px: float = 1 / 791      # [mm/px]
    um_per_px: float = mm_per_px * 1000.0  # [um/px]

    nidaq_sample_rate: float = 5000.0 # Hz
    control_nir_fps: float = 40.0
    save_nir_fps: float = 20.0

    # --- Segmentation parameters ---
    # (alternative, pre-finetuning weights: g5ht-pipeline/segment/worm_segmentation_best_weights_0310.pt)
    segmentation_weights: str = str(_SEGMENT_DIR / 'worm_segmentation_best_weights_FINETUNED.pt')
    n_spline_points: int = 101
    batch_size: int = 32
    segmentation_threshold: float = 0.5  # threshold for segmentation mask (0-1)
    keep_seg: bool = True  # whether to keep segmentation masks (True) or just skeletons (False)
    keep_proba_seg: bool = False  # whether to keep segmentation probabilities (True) or just binary masks (False)
    #    segmentation params related to segmentation postprocessing. these params are for hysteresis refinement. default is False, currently troublehsooting if this works well
    # doesn't work well, moving forward to finetuning the weights
    refine_seg_hyst: bool = False # whether to use hystersis refinement on segmentation probabilities before masking, or to use default mask cleanup
    hyst_low: float = 0.005
    hyst_high: float = 0.5
    hyst_close_size: int = 10
    smooth_skeleton: bool = False
    savgol_window: int = 31
    savgol_polyorder: int = 3

    # --- Image analysis parameters ---
    img_ds: int = 2                       # downsampling factor (pixels)
    img_threshold: float = 0.5            # brightness threshold (0-1)
    dilrode_iters: int = 10               # dilate/erode iters in NATIVE px
    centerline_filter_length: int = 31    # centerline smoothing (NATIVE px)
    n_bb_angles: int = 1000               # number of backbone angles

    # --- Locomotion parameters ---
    gstv_k: int = 2                       # GSTV group size (frames)
    gstv_lam: float = 0.1                 # GSTV regularization
    reversal_length_frames: int = 10       # frames for reversal detection (0.5 sec @20Hz)

    # --- Posture / curvature parameters ---
    # Head curvature: arc-length positions (μm) of points 1, 5, 8.
    head_curv_dists_um: tuple = (0.0, 35.4, 61.9)
    # Fixed physical spacing between spline points assumed by the paper.
    spline_spacing_um: float = 8.85
    # Number of body angles θ_{i,i+1} used for body curvature (i = 1..N);
    # 31 angles ≈ first ~265 μm of the spline.
    body_curv_n_angles: int = 31
    # Angular velocity: Savitzky-Golay smoothing of d θ_{1,2}/dt.
    angular_vel_window_s: float = 15.0    # window width (s) → 300 frames @20Hz
    angular_vel_polyorder: int = 1        # 'linear' Savitzky-Golay filter

    max_trigger_mismatch: int = 30

    # # Connected-component selection strategy:
    # #   "largest"   -> keep the biggest component (original R behaviour)
    # #   "worm_like" -> score components by shape (elongated, central, non-border)
    # #                  with a hard area gate; better for padded / noisy frames.
    # component_method: str = "largest"

    # area_min: int = 1000             # minimum area of detected worm-like object (DS pixels)
    # area_max: int = 90000            # maximum area of detected worm-like object (DS pixels)
    # max_centroid_jump: int = 50      # maximum allowed centroid jump between frames (pixels)

    # # --- Spline knot locations ---
    # # bbKnots = c(0, 0.05, 1:9/10, 0.95, 1)
    # bb_knots: np.ndarray = field(
    #     default_factory=lambda: np.array(
    #         [0.0, 0.05] + [i / 10 for i in range(1, 10)] + [0.95, 1.0]
    #     )
    # )
    # # widthKnots = 0:30/30
    # width_knots: np.ndarray = field(
    #     default_factory=lambda: np.arange(31) / 30.0
    # )
    # # intensityKnots = seq(0, 1, length.out=50)
    # intensity_knots: np.ndarray = field(
    #     default_factory=lambda: np.linspace(0, 1, 50)
    # )

    # def __post_init__(self) -> None:
    #     self.bb_knots = np.asarray(self.bb_knots, dtype=float)
    #     self.width_knots = np.asarray(self.width_knots, dtype=float)
    #     self.intensity_knots = np.asarray(self.intensity_knots, dtype=float)