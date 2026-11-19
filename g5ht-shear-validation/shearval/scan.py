"""Scan a recording for volumes with large shear and for volumes the pipeline failed to correct.

For each sampled volume (RFP channel only, to halve I/O):

* ``raw_range_um``: extent of the ``pc_ls`` trajectory in the raw volume = how much the worm
  moved during the z-scan (what needs correcting).
* ``pipe_residual_um``: extent of the trajectory ``pc_ls`` still finds in the pipeline's
  ``shear_corrected`` output (what was left uncorrected). Large residual with large raw motion =
  pipeline failure; large residual with small raw motion = the pipeline *introduced* shear.
* adjacent-plane NCC of both.

I/O: ~22 MB from the nd2 + ~20 MB from the tif per volume. The default samples ~60 volumes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import RFP, XY_PIXEL_UM
from .metrics import adjacent_ncc
from .methods import run_method


def _extent(params):
    p = params[:, 1:]
    return float(np.linalg.norm(np.ptp(p, axis=0)))


def scan(rec, indices=None, n=60, bin=4, with_pipeline=True, progress=True) -> pd.DataFrame:
    """DataFrame indexed by volume. ``indices`` overrides the evenly spaced sample of ``n`` volumes."""
    if indices is None:
        indices = np.unique(np.linspace(0, rec.n_volumes - 1, n).astype(int))
    pipe_idx = set(rec.pipeline_indices()) if with_pipeline else set()
    failures = rec.shear_failures() if with_pipeline else {}
    it = indices
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(indices, desc="scan")
    rows = []
    for i in it:
        raw = rec.raw(int(i), channels=(RFP,))
        r = run_method("pc_ls", raw, warp=False, bin=bin)
        row = dict(volume=int(i), raw_range_um=_extent(r.params) * XY_PIXEL_UM,
                   raw_adj_ncc=float(np.nanmean(adjacent_ncc(raw, bin=bin))),
                   raw_rfp_mean=float(raw[:, RFP].mean()))
        if int(i) in pipe_idx:
            pv = rec.pipeline(int(i), channels=(RFP,))
            rp = run_method("pc_ls", pv, warp=False, bin=bin)
            row.update(pipe_residual_um=_extent(rp.params) * XY_PIXEL_UM,
                       pipe_adj_ncc=float(np.nanmean(adjacent_ncc(pv, bin=bin))),
                       pipe_failed_slices=len(failures.get(int(i), [])))
        rows.append(row)
    return pd.DataFrame(rows).set_index("volume")
