"""A common anterior-posterior (A-P) axis across worms, from hand-matched landmarks (notebook 22).

Every recording is straightened onto the same grid (anterior = column 0), but each worm's anatomy sits at different
columns. Here the user matches a few anatomical landmarks of each worm to those of a reference worm (worm001) on RFP
z-max projections; a monotone piecewise-linear map through the landmark pairs then puts any A-P array of that worm
on the reference worm's axis.

    config      every adjustable parameter (``Config().with_(...)``, ``cfg.table()``)
    mapping     ``ApMap`` (landmarks -> map), ``warp_columns`` / ``warp_native``, leave-one-out error, segment table
    data        RFP anatomy images, A-P kymographs, landmark files (``<dataset>/landmarks/ap_landmarks.json``)
    tool        ``ap_align_tool(cfg)``: the interactive landmark tool (needs ``%matplotlib widget``)
    figures     validation figures: landmarks, RFP profiles, leave-one-out, kymographs and averages before / after
    run_apalign ``g5ht-analysis apalign --stage status|figures``

Use the saved map elsewhere:

    from g5ht_analysis.apalign import data as AD, mapping as AM
    m = AD.load_map('worm004')                       # None until the worm is labelled
    K_on_ref_axis = AM.warp_columns(K, m, valid)     # K (..., 166) on worm004's own columns
"""
