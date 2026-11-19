"""Behaviour states from the 20 Hz NIR kinematics, nose / head bending, and how both relate to the signal
(notebook 17).

    config     every parameter (bend, feat, model, evoke) on top of the kinematics / global1d sections
    bends      nose, head and body bending angles; bending events (three consecutive extrema); frequency, amplitude
    features   the 20 Hz feature matrix of the classifiers (travel, posture, curvature, head, nose)
    model      Gaussian HMM (hmmlearn) pooled over worms, choice of K, GMM baseline, decoding, naming, bouts
    data       load(cfg): global1d Data + kinematics + P's + bending + state columns
    evoke      states / bending against the global signal S
    spatial    states / bending against the A-P kymograph
    figures    the notebook figures and state movies
    run_states CLI and Slurm stages: basis -> features -> fit -> decode -> summary
"""
