"""Spatial structure of the signal along the head and its relation to behaviour.

    spatiotemporal (+_figures)   time × A-P kymograph coupling: features, gain maps, per-bin encoding, nested decoding, gating
    kernel_decode (+_figures)    explicit spatiotemporal weight maps W(x, τ): L / S / F models, encoding rank-1 vs full, power
    space_info (+_figures)       level + deviation modes: does the changing pattern add information beyond the level?
    voxel_acf                    per-voxel autocorrelation and the peak-lag time-scale map (ported from the legacy notebook)
    pixel_maps                   per-pixel onset latency and pixelwise ridge R² / FDR / kernel maps (ported from qc_dash)
    run_spatiotemporal / run_kernel / run_space_info   stage drivers (``g5ht-analysis <study>``)
"""
