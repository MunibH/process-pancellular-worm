# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/qc/__init__.py
# Verbatim legacy code; reads processed stages .npz + nir h5 (Dash QC app). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
from .session import QCSession, NirVideo, Encounter, session_from_proc, VIEWS
from .app import build_app, launch, stop_all, default_port, find_free_port
__all__ = ["QCSession", "NirVideo", "Encounter", "session_from_proc", "build_app", "VIEWS", "launch", "stop_all", "default_port", "find_free_port"]