"""Validated dimensionality reduction of g5ht volumetric dR/R0 (was the g5ht_dimred package).

    from g5ht_analysis.dimred.pipeline import run, load
    res = run('/path/worm.nd2')                    # -> <OUT_DIR>/dimred/default/
    r = load('/path/worm.nd2', run='default')      # decompositions, summary, feature tables

Modules: constants (DimRedConfig, windows, ROI order), data (DimRedData, load_inputs, smoothing / pooling),
methods (PCA / ICA / NMF / parcels / DMD / complex PCA), validation (SVCA, nulls, bi-CV, reliability, screens),
dynamics (propagation, lag-distance, onset spread), encounter (coding directions), export (components.h5, tidy
tables), compare (cross-dataset), posture_verdict, report, plots, pipeline, coherence_clustering (Ruetten-style
spectral clustering, ported from archive/dimred_v0), run_dimred (CLI + Slurm stage table).
CLIs: ``python -m g5ht_analysis.dimred.compare``, ``python -m g5ht_analysis.dimred.posture_verdict``.
"""
