"""The 1-D global signal vs behaviour, one dataset at a time (notebook 15).

    config      every adjustable parameter in one ``Config`` (load / prep / detect / metrics / style)
    data        ``load(cfg)`` -> ``Data``: one recording's per-volume table in the chosen units
    excursions  rise / fall detection (find_peaks = the legacy rule, zigzag, derivative) and per-event metrics
    validation  noise floor, parameter sweep, per-event robustness, method agreement, legacy reproduction
    analyses    the earlier 1-D readouts (signal_behavior, velocity_coupling, scale_metrics, reversal decays) on one worm
    figures     every figure of the notebook (style knobs in ``cfg.style``)
    run_global1d  ``g5ht-analysis global1d``: excursion tables / figures for one or all worms without the notebook
"""
