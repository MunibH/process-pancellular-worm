"""Flow dynamics of one recording (notebook 20): the stlk_bc apparent-flow field, zigzag rises / falls, where the
"release" and the "sink" sit along the A-P axis, per-position kinetics, and whether non-uniform kinetics alone
reproduce the "contraction" that follows each release.

Self-contained: nothing is imported from ``g5ht_analysis.flow``. Data support comes from ``common`` (registry,
Recording, paths, io, style), the A-P coordinate from ``spatial.spatiotemporal.ap_um`` and the rise / fall detector
from ``global1d.excursions`` (so the events are the ones of notebooks 15 / 19).

    config     every parameter
    data       loading one worm, the flow cache, the events
    estimate   the estimator (multi-frame Lucas–Kanade / structure tensor; centred and past-only fields)
    project    kymographs, series, event-triggered averages, tracers
    release    source / sink localisation
    kinetics   per-position rise / decay rates, no-transport models, transport signatures
    synthetic  ground-truth movies (zero-flow illusions and a true contraction)
    figures    every figure
    movies     side-by-side movie and event clips
    run_flowdyn   CLI stages + Slurm
"""
