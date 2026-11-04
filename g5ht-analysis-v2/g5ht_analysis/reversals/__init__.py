"""Reversals: locomotion-state labelling, reversal GLMs, decay comparison, state decoding, presentation figures.

    states          sustained-entry / persistent forward-pause-reverse labels (state2, rev_onset10) + QC figures
    rev_glm         per-worm logistic GLM for P(reverse): level vs kymograph; drop-vs-reversal statistics
    decay_compare   decays of the level followed by a reversal vs not; residual tests; phase of the fall
    state_glm       multinomial GLM + HMM ethogram decoding (and state_glm_figures)
    figures         presentation figures of the reversal story (+ the superseded rev_glm figures)
    run_rev_glm / run_state_glm   drivers (``g5ht-analysis rev-glm`` / ``state-glm``)
"""
