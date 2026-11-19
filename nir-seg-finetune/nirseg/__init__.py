"""Finetuning + validation of the g5ht NIR worm-segmentation UNet.

Workflow (each step is a `python -m nirseg <cmd>` subcommand; see README.md):
    extract -> sam -> [hand cleanup in labelme] -> build -> train -> validate / cv / video-qc
"""
__version__ = "0.1.0"
