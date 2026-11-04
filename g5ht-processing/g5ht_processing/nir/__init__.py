"""NIR behaviour pipeline: sync -> segmentation -> spline -> orientation (+ DLC check) -> locomotion -> posture.

Outputs live in ``<dataset>/nir/``: ``nir_rez.h5`` (format 2), ``sync_results.h5``, ``nir_params.json``,
figures and videos. ``aggregate.load_behavior`` puts everything on the confocal volume clock.
"""
from .params import Params  # noqa: F401
