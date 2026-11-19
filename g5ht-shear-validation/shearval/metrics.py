"""Quality metrics for a corrected volume (no ground truth) and a comparison table.

None of these is a ground truth on real data -- each can be gamed:

* ``adj_ncc``: mean NCC between neighbouring planes (inside the worm). Higher = better aligned, but
  an over-eager registration that warps anatomy onto its neighbour also raises it.
* ``mip_sharp``: normalised gradient energy of the z-MIP. Shear smears/doubles structures in the
  MIP, so sharper is better; less gameable than adj_ncc.
* ``residual_px``: RMS of the translation trajectory that ``pc_ls`` still finds in the *output*
  (re-estimating shear after correction). ~0 = nothing left to correct. Biased in favour of
  phase-correlation methods, so read it together with the others.
* ``roughness_px``: RMS second difference of the method's own trajectory. The worm cannot jerk
  between planes 13 ms apart, so a rough trajectory means noisy pair estimates.

The synthetic benchmark (``synthetic.py``) is the only place with a true error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import RFP
from .pairwise import ncc, prep_stack, signal_mask


def _P(stack, channel=RFP, bin=2):
    return prep_stack(stack[:, channel], bin=bin, sigma=1.0, compress="sqrt")


def adjacent_ncc(stack, channel=RFP, k=1, bin=2):
    """(Z-k,) NCC between planes z and z+k, inside the union of their signal masks."""
    P = _P(stack, channel, bin)
    out = []
    for z in range(len(P) - k):
        m = signal_mask(P[z]) | signal_mask(P[z + k])
        out.append(ncc(P[z], P[z + k], m) if m.sum() > 50 else np.nan)
    return np.array(out)


def mip_sharpness(stack, channel=RFP, bin=1):
    """Gradient energy of the z-MIP normalised by its intensity (scale invariant)."""
    mip = _P(stack, channel, bin).max(0)
    gy, gx = np.gradient(mip)
    m = signal_mask(mip)
    return float(((gy ** 2 + gx ** 2)[m]).mean() / (mip[m].mean() ** 2 + 1e-12))


def residual_shear(stack, channel=RFP, bin=2):
    """Translation trajectory (Z, 2) that ``pc_ls`` still finds in ``stack``."""
    from .methods import run_method

    r = run_method("pc_ls", stack, warp=False, channel=channel, bin=bin)
    return r.params[:, 1:]


def roughness(params):
    if params is None:
        return np.nan
    d2 = np.diff(params[:, 1:], n=2, axis=0)
    return float(np.sqrt((d2 ** 2).sum(1).mean()))


def evaluate(result_or_stack, channel=RFP) -> dict:
    """Metrics dict for a ``ShearResult`` (or a bare stack)."""
    from .transforms import ShearResult

    if isinstance(result_or_stack, ShearResult):
        st, params, name, rt = result_or_stack.corrected, result_or_stack.params, result_or_stack.method, \
            result_or_stack.runtime_s
    else:
        st, params, name, rt = result_or_stack, None, "stack", 0.0
    res = residual_shear(st, channel)
    row = {
        "method": name,
        "adj_ncc": float(np.nanmean(adjacent_ncc(st, channel))),
        "adj_ncc_min": float(np.nanmin(adjacent_ncc(st, channel))),
        "mip_sharp": mip_sharpness(st, channel),
        "residual_px": float(np.sqrt(((res - res.mean(0)) ** 2).sum(1).mean())),
        "residual_max_px": float(np.abs(res - res.mean(0)).max()),
        "roughness_px": roughness(params),
        "range_px": float(np.linalg.norm(np.ptp(params[:, 1:], axis=0))) if params is not None else np.nan,
        "rot_range_deg": float(np.degrees(np.ptp(params[:, 0]))) if params is not None else np.nan,
        "runtime_s": rt,
    }
    if hasattr(result_or_stack, "info") and "failed" in result_or_stack.info:
        row["n_failed"] = len(result_or_stack.info["failed"])
    return row


def compare(results: dict, channel=RFP) -> pd.DataFrame:
    """One row per method; ``results`` is ``{name: ShearResult}``."""
    return pd.DataFrame([evaluate(r, channel) for r in results.values()]).set_index("method")
