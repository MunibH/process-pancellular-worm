"""Reaction-diffusion models of the z-projected g5HT movie.

    neural_pde            the neural / low-rank reaction-diffusion UDE (torch; input = the flow cache)
    neural_pde_figures    figures of notebook 11
    run_neural_pde        the study driver (`g5ht-analysis neural-pde --stage ...`) and its Slurm stage table
    reaction_diffusion_1d the earlier geometry-constrained 1-D model (reads registered TIFFs; legacy input path)
"""
