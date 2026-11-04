"""The confocal pipeline: one module per step, ``stage1``/``stage2`` orchestrate them.

Stage 1 (``g5ht stage1``, steps 1-7, per recording from the raw ``.nd2``):
    1  shear_correct   slice-to-slice rigid elastix registration on RFP       -> shear_corrected/NNNN.tif
    2  channel_align   3-D rigid GFP->RFP transform per volume, median, apply  -> txt/, chan_align.txt,
                                                                               chan_align_params.csv, channel_aligned/
    3  bleach_correct  block-wise multiplicative bleach correction             -> bleach_corrected/ + diagnostics
    4  mip             max projections + movie                                 -> mip_bleach_corrected.tif/.mp4/_frames.json, means.png
    5  z_select        sharpness-tracked consistent z-slice selection          -> sharpness.csv, z_selection.csv (+ png)
    6  segment         DeepLabV3+ worm mask on the RFP MIP                      -> label.tif, frames.json
    7  spline          centerline from the mask                                -> spline.json, dilated.tif, spline.tif

Manual: nose annotation (``notebooks/annotate_nose.ipynb`` -> ``orient_nose.csv``).

Stage 2 (``g5ht stage2``, steps 8-11):
    8  orient          head/tail orientation of the spline (Viterbi + nose constraints) -> oriented.json
    9  warp            straighten each volume along the oriented spline        -> warped/, masks/
    10 select_fixed    choose the reference volume                             -> fixed_NNNN.tif, fixed_mask_NNNN.tif
    11 register        elastix registration of every volume to the fixed one   -> registered_elastix/ (+ _masks/)
    metadata           <dataset>/metadata.json
"""
