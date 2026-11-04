"""Interactive viewers and volume visualisations for one recording.

    widgets      frame scrubber, kymograph / frames / ROI / RFP-mode / mask / baseline views, RFP profile tool
    walkthrough  the exploratory g5ht_processing.preproc usage (population traces, voxel maps, dry runs, annotation)
    roi3d        plotly 3-D overlay of the labelme ROIs on the RFP anatomy (HTML)
    movies       3-axis MIP GIF, 3-D wall-MIP animation, side-view signal movie, z-slice GIF
"""
from ..common.recording import Recording, Session  # noqa: F401
