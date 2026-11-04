"""2-D optical flow of the z-projected g5HT pattern.

    flow      TV-L1 / ILK / Farneback flow of the normalised z-projection, derived fields, events, noise controls, pooling
    methods   the flow-method bench (stlk_bc, tvl1_gated, farneback, kymo1d) with the signal gate and warp-R² scoring
    group     1-D projections, event-triggered velocities and release spread of the chosen estimator across worms
    figures   every figure of notebooks 09 / 10 (returns matplotlib Figures)
    movies    full-recording and event-clip movies (FlowMovie, BenchMovie)
    run_flow  the study driver (`g5ht-analysis flow --stage ...`) and its Slurm stage table
"""
