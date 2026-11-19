"""Signal <-> behaviour, one recording at a time (notebook 19).

Relates the global 1-D signal S and the A-P kymograph K(x, t) to a fixed set of behaviours: velocity, speed, the
envelope of the posture velocity (amount of movement), pumping and nose bending.

Every analysis and figure of the notebook is implemented HERE; the notebook imports only this package. The package
builds on the shared foundations that PRODUCE the data, so the numbers are the same as in the other notebooks:
    global1d.data / excursions    S, velocity, states, kymograph; zigzag rises / falls (notebook 15)
    kinematics.data / basis       20 Hz centrelines, eigenworms, v_posture (notebook 16)
    nose.metrics                  the nose bending angle, its envelope and frequency (notebook 18)
    common.*                      signal helpers, state rules, shift nulls, style

    config     every parameter (env, beh, ev, an, ap) on top of the notebook-15/16/18 sections
    envelope   upper / lower envelope of v_posture
    data       load(cfg), the behaviour registry, zigzag events
    events     behaviour bouts and their metrics (durations, intervals, signal around them)
    analyses   correlations, lags, binned trends, phase plane, slow cycle, integration, triggered averages, slope, hazard
    ap         kymograph, r(x, tau) maps, onset-triggered kymographs
    apstruct   the A-P signal from the ground up: common mode + residual, domains, kinetics, encoding beyond m
    smotion    S against the motion energy (level, change before / after, lags; one worm and pooled)
    figures    all figures
    run_sigbeh CLI / Slurm: per-worm summary tables
"""
