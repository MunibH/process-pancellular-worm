"""Nerve-ring cross-section on a common (M-L, D-V) frame across worms (notebook 23).

    config    every adjustable parameter
    ring      pure numpy: the donut model (centre, inner / outer edge at 4 sides), the map between two worms' rings,
              resampling onto the reference worm's section, unrolling into (angle, normalised radius)
    data      nr_landmarks.json (A-P band + ring per worm), section images, the cached signal sections, stacks
    tool      the interactive tool (ipympl): pick the band, fit the ring
    figures   validation and result figures
    run_nralign   command line: status / extract (Slurm) / figures

Builds on ``apalign`` (notebook 22): each worm's A-P band starts where its saved A-P map predicts it, and the D-V
flip saved there is the one used here.
"""
