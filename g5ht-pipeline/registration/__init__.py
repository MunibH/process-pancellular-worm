"""Registration toolkit for g5ht: elastix presets, modular registration, QC metrics, diagnostics.

Modules
-------
data          dataset paths, fixed/moving loading, on-the-fly regeneration of ``warped/`` volumes,
              posture-based frame difficulty + benchmark frame sampling
elastix_presets  named elastix parameter presets (``baseline_unit`` = the original ``reg.register``,
              ``baseline`` = the same at the physical voxel size; ``_iso`` / ``_mask`` flavors)
              and a writer for elastix ``.txt`` parameter files
elastix_register ``register_volume`` (one volume, any preset, optional warm start), deformation
              field / Jacobian extraction
metrics       registration quality metrics (global/local NCC, NMI, SSIM, edge alignment,
              foreground Dice, Jacobian folding statistics, temporal-template sharpness)
hierarchical  posture clustering + anchor/medoid warm-start strategy
adaptive      per-dataset preset selection and per-frame QC fallback
diagnostics   multi-planar, overlay, difference-map and deformation-grid figures
benchmark     CLI that runs presets/strategies on sampled frames and writes CSV + figures

Usage, presets, voxel size and benchmark status: ``registration/README.md``.
"""
