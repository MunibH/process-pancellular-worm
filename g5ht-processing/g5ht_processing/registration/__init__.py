"""Registration toolkit: elastix presets, modular registration, benchmark, automatic selection.

Modules
-------
data             benchmark dataset paths, fixed/moving loading, regeneration of ``warped/`` volumes,
                 posture-based frame difficulty + benchmark frame sampling
elastix_presets  named elastix parameter presets (``baseline_unit`` = the original recipe at unit
                 spacing, ``baseline`` = the same at the physical voxel size; ``_iso`` / ``_mask``
                 flavors; ``p1>p2`` fallback chains) and a writer for elastix ``.txt`` files
elastix_register ``register_volume`` (one volume, any preset, optional warm start), deformation
                 field / Jacobian extraction
metrics          re-export of :mod:`g5ht_processing.common.metrics`
hierarchical     posture clustering + anchor/medoid warm-start strategy
adaptive         per-dataset preset selection (``selected_preset.json`` / ``selected_wholistic.json``
                 under ``REG_EVAL_DIR``), per-frame QC fallback
diagnostics      multi-planar, overlay, difference-map and deformation-grid figures
benchmark        ``g5ht benchmark <cmd>``: run presets/strategies on sampled frames, score, select
launch_benchmark ``g5ht benchmark launch``: the dependent Slurm job chain for one dataset
wholistic_bridge WHOLISTIC refinement inside the benchmark (needs the wholistic_registration venv)

Production only needs ``g5ht register`` (preset ``auto`` = the benchmark selection, else
``baseline``) followed by ``g5ht wholistic --preset auto``.
"""
from __future__ import annotations

import json
import os

from ..common.imaging import VOXEL_SIZE_XYZ_UM
from ..common.paths import REG_EVAL_DIR


def _dataset_name(nd2_path):
    base = os.path.basename(str(nd2_path).rstrip("/"))
    return base[:-4] if base.endswith(".nd2") else base


def selection_status(nd2_path, kind="preset"):
    """Human-readable benchmark selection of one dataset (``kind``: ``preset`` or ``wholistic``).

    Returns ``(text, selection dict or None)``; ``text`` flags missing, stale (voxel size or
    elastix source changed) and "none" verdicts, mirroring what ``auto`` will do.
    """
    sel = REG_EVAL_DIR / _dataset_name(nd2_path) / f"selected_{kind}.json"
    fallback = "baseline" if kind == "preset" else "recommended"
    if not sel.is_file():
        return f"(no benchmark) -> {fallback}", None
    d = json.load(open(sel))
    vox = d.get("voxel_size_xyz_um")
    if vox is None or any(abs(a - b) > 1e-3 for a, b in zip(vox, VOXEL_SIZE_XYZ_UM)):
        return f"(stale: voxel size {vox}) -> {fallback}", d
    best = d.get("best_preset")
    if kind == "wholistic":
        el = sel.parent / "selected_preset.json"
        elastix = json.load(open(el))["best_preset"] if el.is_file() else None
        if d.get("refines") is None or d["refines"] != elastix:
            return f"(stale: benchmarked on {d.get('refines')!r}, elastix selection {elastix!r}) -> re-run benchmark", d
        if best == "none":
            return f"none: skip WHOLISTIC ({d.get('reason', '')})", d
    ranking = {r["method"]: r for r in d.get("ranking", [])}
    if best in ranking and not ranking[best].get("eligible", True):
        return f"(nothing eligible) -> {fallback}", d
    return (best[3:] if str(best).startswith("fb:") else best), d


def presets_report(nd2_paths=()) -> str:
    """The elastix preset grammar, the benchmark sweep, the fallback chains and, for each given
    dataset, its elastix selection and WHOLISTIC verdict (what ``auto`` resolves to)."""
    from .elastix_presets import FALLBACK_CHAINS, SWEEP

    lines = [f"""elastix presets (g5ht register --preset / stage2 --reg-preset), voxel size (x, y, z) = {VOXEL_SIZE_XYZ_UM} um:
  baseline            the original recipe (MI, rigid/affine/3x B-spline 128-64-32 x 0.36 um), physical spacing
  baseline_unit       the original unit-spacing recipe (legacy reference only)
  affine_only         rigid + affine (NCC)
  <m>_g<um>_be<w>     rigid -> affine -> one multi-level B-spline; m in ncc|mi|msd, final grid in um,
                      bending-energy weight w (e.g. ncc_g6_be3)
  ..._fast/_xfast/_nonlin   fewer iterations / samples, B-spline stage only
  ..._iso             estimate on z-upsampled (0.36 um isotropic) volumes, apply at original resolution
  ..._mask            stage 0 aligns the worm masks (signed-distance maps) first
  p1>p2>...           per-volume fallback chain (next preset if a result folds / does not improve)
  auto                the dataset's benchmark selection (below)""",
             "\nbenchmark sweep (registration.elastix_presets.SWEEP):\n  " + " ".join(SWEEP),
             "fallback chains (FALLBACK_CHAINS):\n  " + "\n  ".join(FALLBACK_CHAINS),
             f"\nper-dataset selections ({REG_EVAL_DIR}/<dataset>/):"]
    if not nd2_paths:
        lines.append("  (give --nd2 / --section to list datasets)")
    for p in nd2_paths:
        lines.append(f"  {_dataset_name(p)}\n    elastix  : {selection_status(p, 'preset')[0]}"
                     f"\n    WHOLISTIC: {selection_status(p, 'wholistic')[0]}")
    return "\n".join(lines)
