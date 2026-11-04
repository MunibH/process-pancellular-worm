"""g5ht_processing: the data-processing pipeline for g5ht recordings.

Sub-packages (in pipeline order):

    common        paths, dataset registry, imaging constants, shared I/O + image helpers
    confocal      stage 1 (steps 1-7) and stage 2 (steps 8-11) of the confocal pipeline
    registration  elastix presets, benchmark and automatic preset selection
    wholistic     thin driver for the external WHOLISTIC fine-tuning (own env, GPU)
    export        TIFF -> Zarr export, metadata.json, labelme ROI tools
    nir           NIR behaviour pipeline (sync, segmentation, spline, orientation, locomotion, posture, pumping)
    preproc       the two-stage preprocessing (extract -> signal), encounter labelling, QC, Studio
    qc            validation of processed output, status report
    slurm         one generic Slurm array launcher + per-task runner

Command line: ``g5ht --help`` (see GUIDE.md).
"""
__version__ = "0.2.0"
