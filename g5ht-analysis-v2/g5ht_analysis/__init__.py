"""g5ht_analysis: analyses of whole-brain GRAB-5HT recordings (successor of g5ht-analysis).

    common      registry (worms.csv), paths/caches, style, signal/stat/event helpers, Recording, per-worm tables
    viewers     interactive QC viewers for one recording, 3-D ROI overlay, MIP movies
    artifacts   motion / posture artifact story, posture-amplitude model, benchmarks, registration comparison, RRR
    dimred      validated dimensionality reduction (+ coherence spectral clustering)
    behavior    global signal vs locomotion: normalisation + decoding, encoding scales, velocity coupling, groups
    reversals   locomotion states, reversal GLMs, decay comparison, presentation figures
    spatial     time x A-P coupling, kernel decoding, spatial information, voxel ACF, pixel maps
    flow        2-D optical flow of the z-projection, method bench, group summaries, movies
    pde         neural reaction-diffusion fits, 1-D geometry model
    legacy      verbatim pre-preprocessed.zarr code (catalogue in legacy/README.md)

Command line: ``g5ht-analysis --help``; see GUIDE.md.
"""
__version__ = "0.2.0"
