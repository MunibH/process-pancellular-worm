"""Recording quality control with a saved "usable" decision (notebook 25).

    config    every adjustable parameter, including the thresholds of the automatic checks
    data      which recordings, what must exist first, build / load of the per-recording QC cache
    checks    the automatic checks (a guide; the decision is made by hand)
    figures   one recording in full: space, time, signal, behaviour, tracking; cohort overviews
    tool      the decision tool (ipywidgets)
    run_recqc command line: status / build (Slurm) / figures

The decision itself lives in ``common.usable`` (``<dataset>/qc/usable.json``) and is read through
``common.registry.usable()``.
"""
