"""Centerline methods and their registry.

A method is ``fn(mask, **kw) -> (pts, diag)``: ``mask`` is one (H, W) bool frame, ``pts`` an (N, 2)
float (y, x) ordered polyline (direction arbitrary; (0, 2) when nothing can be estimated) and
``diag`` a dict of scalar diagnostics (missing keys are filled with NaN). :func:`run_method` times
it and returns a :class:`CenterlineResult`. Add a method with::

    @register_method("my_method", some_param=1.0)
    def my_method(mask, some_param=1.0, **_):
        ...
        return pts, diag

The ladder (each rung changes one thing, so improvements are attributable):

m0_baseline   the exact step-7 code (dilate 8, erode 40, skeletonize, delete junctions, largest
              path, walk from an end); int output.
m1_diameter   same skeleton, graph-diameter ordering (double BFS) instead of junction deletion.
m2_march      m1 + trim one local half-width off each end (drops the fork spur) + the SWT greedy
              tangent-cone march to the mask boundary (both ends: orientation is unknown here).
m3_geotip     m1 + trim + *geodesic* tip extension: the trimmed path is centred on the EDT ridge,
              then each end is routed along the ridge to the farthest in-mask point ahead of it; at
              a frame cut the end's own tangent and curvature are continued to the frame.
m4_collar     core relative to the local half-width (collar_frac) instead of the fixed 40 px
              erosion, + diameter + trim + geodesic tips.
m5_relax      m4 + curvature relaxation (turns > 22 deg relaxed toward the chord midpoint, inside
              the mask, tips fixed). A second ridge-centring pass was tried here and dropped: next to
              a frame cut it re-dragged the already-centred samples and kinked the junction.
m6a_splprep   m5 + weighted cubic B-spline (s = 2N, tip weights 3) + 1.2 px arc-length resample.
m6b_angle     m5 + SWT angle-space quadratic B-spline fit integrated back to a curve + resample.
m7_geodesic   geodesic interior: the skeleton between the trimmed ends is replaced by the EDT-ridge
              geodesic between them (no skeleton pixels in the output), then m4 tips, m5 relaxation
              and m6a smoothing.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import curves, stages
from .stages import R_CLOSE, R_ERODE

METHODS: dict[str, callable] = {}
DEFAULTS: dict[str, dict] = {}

DIAG_KEYS = ("n_skel_px", "n_endpoints", "n_junctions", "n_components", "n_cycles", "trim_len_0", "trim_len_1",
             "ext_len_0", "ext_len_1", "border_hit_0", "border_hit_1", "max_center_disp", "n_relaxed",
             "n_points", "arc_len")

COLLAR = dict(r_close=R_CLOSE, collar_frac=0.45, local_width_win=61, trim_frac=1.0, tip_mask="closed", power=2.0)
FIXED = dict(r_close=R_CLOSE, r_erode=R_ERODE, trim_frac=1.0, tip_mask="closed", power=2.0)
CONDITION = dict(relax_deg=22.0, half=0, end_taper=6)


def register_method(name, **defaults):
    """Decorator adding ``fn`` to :data:`METHODS` (re-registering a name replaces it)."""
    def deco(fn):
        METHODS[name] = fn
        DEFAULTS[name] = defaults
        return fn
    return deco


def list_methods():
    return list(METHODS)


@dataclass
class CenterlineResult:
    method: str
    pts: np.ndarray
    diag: dict = field(default_factory=dict)
    runtime_s: float = float("nan")

    @property
    def ok(self) -> bool:
        return len(self.pts) >= 2


def _fill_diag(diag, pts):
    out = {k: float("nan") for k in DIAG_KEYS}
    out["reason"] = ""
    out.update(diag or {})
    out["n_points"] = int(len(pts))
    out["arc_len"] = curves.total_length(pts)
    for k in ("border_hit_0", "border_hit_1"):
        if isinstance(out[k], float) and math.isnan(out[k]):
            out[k] = False
    return out


def run_method(name, mask, **kw) -> CenterlineResult:
    fn = METHODS[name]
    params = {**DEFAULTS.get(name, {}), **kw}
    t0 = time.perf_counter()
    pts, diag = fn(np.asarray(mask, bool), **params)
    dt = time.perf_counter() - t0
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts):
        pts = np.clip(pts, 0, np.array(mask.shape, float) - 1)     # smoothing may overshoot the frame by < 1 px
    return CenterlineResult(name, pts, _fill_diag(diag, pts), dt)


def run_methods(names, mask, method_kw=None) -> dict[str, CenterlineResult]:
    method_kw = method_kw or {}
    return {n: run_method(n, mask, **method_kw.get(n, {})) for n in names}


# ---------------------------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------------------------
def _skeleton_path(mask, erosion="fixed", r_close=R_CLOSE, r_erode=R_ERODE, collar_frac=0.45,
                   local_width_win=61, tip_mask="closed", ordering="diameter"):
    """prep -> core -> skeleton -> ordered path. Returns ``(prep, path, diag)``."""
    pm = stages.prep_mask(mask, r_close=r_close, local_width_win=local_width_win, tip_mask=tip_mask)
    if erosion == "fixed":
        core = stages.core_fixed(pm["body"], r_erode)
    elif erosion == "collar":
        core = stages.core_collar(pm["tipmask"], pm["edt"], pm["local_hw"], collar_frac=collar_frac)
    else:
        raise ValueError(erosion)
    skel = stages.skeletonize(core)
    diag = stages.skel_stats(skel)
    path = stages.path_diameter(skel) if ordering == "diameter" else stages.path_junction(skel)
    if len(path) < 5:
        diag["reason"] = "empty" if diag["n_skel_px"] == 0 else "short"
    return pm, path, diag


def _too_short(path, edt) -> bool:
    """Skip end handling on skeletons shorter than two half-widths (nothing trustworthy to extend)."""
    if len(path) < 5:
        return True
    hw = stages._edt_at(edt, path[len(path) // 2])
    return curves.total_length(path) < 2.0 * max(hw, 1.0)


def _trim(pm, path, diag, trim_frac=1.0):
    """Cut the fork/spur region off both ends (no-op on skeletons shorter than two half-widths)."""
    if _too_short(path, pm["edt"]):
        diag.setdefault("reason", "short")
        return path, False
    path, (t0, t1) = stages.trim_ends(path, pm["edt"], frac=trim_frac, local_hw=pm["local_hw"])
    diag.update(trim_len_0=t0, trim_len_1=t1)
    return path, True


def _extend(pm, path, diag, how="geodesic", power=2.0, march_kw=None):
    """Extend both ends to the tips (``how``: 'geodesic' or 'march')."""
    if how == "march":
        path, info = stages.extend_tips(path, pm["tipmask"], pm["edt"], **(march_kw or {}))
    else:
        path, info = stages.extend_tips_geodesic(path, pm["tipmask"], pm["edt"], pm["edt_b"], pm["local_hw"],
                                                 power=power)
    diag.update(info)
    return path


def _ends(pm, path, diag, trim_frac=1.0, how="geodesic", power=2.0, march_kw=None):
    path, ok = _trim(pm, path, diag, trim_frac)
    return _extend(pm, path, diag, how, power, march_kw) if ok else path


def _condition(pm, path, diag, relax_deg=22.0, half=0, end_taper=6, iters=80):
    """Curvature relaxation (and, if ``half > 0``, a ridge-centring pass tapered over the whole
    extension at frame-cut ends; off by default since the extension stage already centres the
    trusted path and a second pass next to a frame cut kinks the junction)."""
    if len(path) < 5:
        return path
    tapers = []
    for end in (0, 1):
        ext = diag.get(f"ext_len_{end}", 0.0)
        hit = diag.get(f"border_hit_{end}", False)
        ext = 0.0 if ext is None or (isinstance(ext, float) and math.isnan(ext)) else float(ext)
        tapers.append(end_taper + (ext if hit else 0.0))
    path, info = stages.center_and_relax(path, pm["tipmask"], pm["edt"], half=half, end_taper=tuple(tapers),
                                         max_turn_deg=relax_deg, iters=iters)
    diag.update(info)
    return path


def _collar_core(mask, r_close=R_CLOSE, collar_frac=0.45, local_width_win=61, trim_frac=1.0, tip_mask="closed",
                 power=2.0):
    """m4 (side branch): collar core + diameter path + trim + geodesic tips. Returns ``(prep, path, diag)``."""
    pm, path, diag = _skeleton_path(mask, "collar", r_close=r_close, collar_frac=collar_frac,
                                    local_width_win=local_width_win, tip_mask=tip_mask)
    path = _ends(pm, path, diag, trim_frac, "geodesic", power)
    return pm, path, diag


def _fixed_core(mask, r_close=R_CLOSE, r_erode=R_ERODE, trim_frac=1.0, tip_mask="closed", power=2.0):
    """m3 and the base of m5-m7: fixed-erosion core + diameter path + trim + geodesic tips.
    The fixed core keeps the blunt end at a frame cut narrow, so its skeleton fork is short and
    the trim clears it; the collar core (m4) leaves a wider blunt end whose longer fork survives
    the trim and bends the end tangent. Returns ``(prep, path, diag)``."""
    pm, path, diag = _skeleton_path(mask, "fixed", r_close=r_close, r_erode=r_erode, tip_mask=tip_mask)
    path = _ends(pm, path, diag, trim_frac, "geodesic", power)
    return pm, path, diag


# ---------------------------------------------------------------------------------------------
# methods
# ---------------------------------------------------------------------------------------------
@register_method("m0_baseline", r_dilation=8, r_erosion=32)
def m0_baseline(mask, r_dilation=8, r_erosion=32, **_):
    """The exact step-7 code path (``g5ht_processing.confocal.spline``)."""
    sp = stages.pipeline().spline
    seg = sp.get_dilated_seg(mask, r_dilation)
    ske = sp.get_ske(seg, r_erosion + r_dilation)
    diag = stages.skel_stats(ske)
    largest = sp.get_largest(sp.make_graph(ske))
    nodes = []
    if len(largest):
        try:
            nodes = sp.follow_nodes(largest)
        except Exception:
            nodes = []
    pts = np.asarray(nodes, float).reshape(-1, 2)
    if len(pts) < 5:
        diag["reason"] = "empty" if diag["n_skel_px"] == 0 else "short"
    return pts, diag


@register_method("m1_diameter", r_close=R_CLOSE, r_erode=R_ERODE)
def m1_diameter(mask, r_close=R_CLOSE, r_erode=R_ERODE, **_):
    _, path, diag = _skeleton_path(mask, "fixed", r_close=r_close, r_erode=r_erode)
    return path, diag


@register_method("m2_march", r_close=R_CLOSE, r_erode=R_ERODE, trim_frac=1.0, tip_mask="closed",
                 max_turn_deg=12.0, w_edt=0.35)
def m2_march(mask, r_close=R_CLOSE, r_erode=R_ERODE, trim_frac=1.0, tip_mask="closed", max_turn_deg=12.0,
             w_edt=0.35, **_):
    pm, path, diag = _skeleton_path(mask, "fixed", r_close=r_close, r_erode=r_erode, tip_mask=tip_mask)
    path = _ends(pm, path, diag, trim_frac, "march", march_kw=dict(max_turn_deg=max_turn_deg, w_edt=w_edt))
    return path, diag


@register_method("m3_geotip", r_close=R_CLOSE, r_erode=R_ERODE, trim_frac=1.0, tip_mask="closed", power=2.0)
def m3_geotip(mask, r_close=R_CLOSE, r_erode=R_ERODE, trim_frac=1.0, tip_mask="closed", power=2.0, **_):
    _, path, diag = _fixed_core(mask, r_close=r_close, r_erode=r_erode, trim_frac=trim_frac, tip_mask=tip_mask, power=power)
    return path, diag


@register_method("m4_collar", **COLLAR)
def m4_collar(mask, **kw):
    _, path, diag = _collar_core(mask, **{k: kw[k] for k in COLLAR if k in kw})
    return path, diag


@register_method("m5_relax", **FIXED, **CONDITION)
def m5_relax(mask, relax_deg=22.0, half=0, end_taper=6, **kw):
    pm, path, diag = _fixed_core(mask, **{k: kw[k] for k in FIXED if k in kw})
    path = _condition(pm, path, diag, relax_deg=relax_deg, half=half, end_taper=end_taper)
    return path, diag


@register_method("m6a_splprep", **FIXED, **CONDITION, s_per_pt=2.0, tip_w=3.0, spacing=1.2)
def m6a_splprep(mask, s_per_pt=2.0, tip_w=3.0, spacing=1.2, **kw):
    path, diag = m5_relax(mask, **kw)
    if len(path) >= 5:
        path = stages.smooth_splprep(path, s_per_pt=s_per_pt, tip_w=tip_w, spacing=spacing)
    return path, diag


@register_method("m6b_angle", **FIXED, **CONDITION, filt_k=15, spacing=1.2, closure="linear")
def m6b_angle(mask, filt_k=15, spacing=1.2, closure="linear", **kw):
    path, diag = m5_relax(mask, **kw)
    if len(path) >= 10:
        path = stages.smooth_anglespace(path, filt_k=filt_k, spacing=spacing, closure=closure)
    return path, diag


@register_method("m7_geodesic", **FIXED, **CONDITION, s_per_pt=2.0, tip_w=3.0, spacing=1.2)
def m7_geodesic(mask, relax_deg=22.0, half=0, end_taper=6, s_per_pt=2.0, tip_w=3.0, spacing=1.2, **kw):
    """Geodesic interior: the skeleton between the trimmed ends is replaced by the EDT-ridge geodesic
    between them; tips, conditioning and smoothing as m6a."""
    ckw = {k: kw[k] for k in FIXED if k in kw}
    pm, path, diag = _skeleton_path(mask, "fixed", **{k: v for k, v in ckw.items() if k not in ("trim_frac", "power")})
    path, ok = _trim(pm, path, diag, ckw.get("trim_frac", 1.0))
    if not ok or len(path) < 5:
        return path, diag
    bb = stages._bbox(pm["tipmask"], 2)
    path = stages.geodesic_path(pm["tipmask"], pm["edt"], path[0], path[-1], power=ckw.get("power", 2.0), bbox=bb)
    path = _extend(pm, path, diag, "geodesic", ckw.get("power", 2.0))
    path = _condition(pm, path, diag, relax_deg=relax_deg, half=half, end_taper=end_taper)
    path = stages.smooth_splprep(path, s_per_pt=s_per_pt, tip_w=tip_w, spacing=spacing)
    return path, diag
