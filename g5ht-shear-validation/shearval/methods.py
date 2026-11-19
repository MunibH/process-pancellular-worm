"""Shear-correction methods and their registry.

A method is a function ``fn(stack, **kw) -> dict`` taking a raw (Z, C, H, W) float32 volume and
returning some of ``params`` (Z, 3), ``center``, ``field`` + ``field_stride``, ``weights``,
``corrected`` and ``info``. :func:`run_method` times it and, unless the method already produced
``corrected``, warps every channel with the returned transform. Add a method with::

    @register_method("my_method")
    def my_method(stack, channel=RFP, **kw):
        ...
        return dict(params=params, center=center)

Built-in methods
----------------
none            identity (the raw volume).
pipeline        the exact stage-1 function ``g5ht_processing...shear_correct_volume`` (elastix rigid,
                chained outward from the brightest plane). Transform not exposed: its translation
                is estimated afterwards (raw vs output) for plotting only.
elastix_chain   re-implementation of the pipeline chain that also returns the per-plane transforms
                and which planes failed; ``preset`` selects the elastix map.
pc_chain        phase-correlation translation, chained from the brightest plane.
pc_ls           phase correlation over offsets 1..K + robust smooth least squares.  (fast default)
ecc_ls          Euclidean ECC (rotation + translation) over offsets 1..K + robust smooth LS.
elastix_ls      elastix rigid over offsets 1..K + robust smooth LS (slow).
pc_template     iterative: register every plane to a z-smoothed template of its corrected
                neighbours (no chain), smooth the trajectory, repeat.
patch_ls        non-rigid / piecewise: global pc_ls, then per-patch pc_ls on overlapping tiles,
                blended into a smooth shift field (captures head swing that a rigid model can't).
"""
from __future__ import annotations

import sys
import time

import numpy as np

from .io import PROCESSING_DIR, RFP
from .pairwise import ESTIMATORS, elastix_pair, ncc, pc_pair, phase_corr, prep, prep_stack, scale_params, \
    signal_mask
from .solve import chain, smooth_absolute, solve_trajectory
from .transforms import ShearResult, apply_correction, rigid_to_field, warp_rigid

METHODS: dict[str, callable] = {}
ROT_RIDGE = 0.05   # pull of the rotation trajectory toward 0 (see solve_trajectory); tuned on synthetic data
DEFAULTS: dict[str, dict] = {}


def register_method(name, **defaults):
    """Decorator adding ``fn`` to :data:`METHODS` (re-registering a name replaces it)."""
    def deco(fn):
        METHODS[name] = fn
        DEFAULTS[name] = defaults
        return fn
    return deco


def list_methods():
    return list(METHODS)


def run_method(name, stack, warp=True, order=3, **kw) -> ShearResult:
    """Run method ``name`` on ``stack`` (Z, C, H, W). ``warp=False`` only estimates the transform."""
    fn = METHODS[name]
    kw = {**DEFAULTS.get(name, {}), **kw}
    t0 = time.perf_counter()
    out = fn(np.asarray(stack, np.float32), **kw)
    z, c, h, w = stack.shape
    center = out.get("center", ((h - 1) / 2, (w - 1) / 2))
    corrected = out.get("corrected")
    if corrected is None and warp:
        corrected = apply_correction(stack, out.get("params"), center, out.get("field"), out.get("field_stride", 1),
                                     order=order)
    return ShearResult(method=name, corrected=corrected, params=out.get("params"), center=tuple(center),
                       field=out.get("field"), field_stride=out.get("field_stride", 1),
                       weights=out.get("weights"), runtime_s=time.perf_counter() - t0,
                       info={**out.get("info", {}), "kwargs": kw})


def run_methods(names, stack, **kw):
    """``{name: ShearResult}``; per-method kwargs can be passed as ``{name: {...}}`` in ``kw``."""
    res = {}
    for n in names:
        mk = kw.get(n, {}) if isinstance(kw.get(n), dict) else {}
        res[n] = run_method(n, stack, **mk)
    return res


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def brightest_plane(stack, channel=RFP):
    return int(np.argmax(stack[:, channel].mean(axis=(1, 2))))


def worm_center(stack, channel=RFP):
    """Intensity centroid (y, x) of the channel MIP -- the rotation centre for rigid methods."""
    mip = stack[:, channel].max(0)
    m = np.maximum(mip - np.percentile(mip, 50), 0)
    if m.sum() == 0:
        return ((mip.shape[0] - 1) / 2, (mip.shape[1] - 1) / 2)
    yy, xx = np.indices(m.shape)
    return (float((yy * m).sum() / m.sum()), float((xx * m).sum() / m.sum()))


def _binned_center(center, bin):
    o = (bin - 1) / 2
    return ((center[0] - o) / bin, (center[1] - o) / bin)


def _prepped(stack, channel, bin, sigma, compress):
    return prep_stack(stack[:, channel], bin=bin, sigma=sigma, compress=compress)


def pairwise_ls(P, center_b, estimator, offsets, est_kw, smooth, huber, dims, rot_ridge=0.0):
    """Pairs at every offset in ``offsets`` -> robust smooth LS. ``P`` is the prepped (binned) stack."""
    nz = len(P)
    pairs = []
    for k in offsets:
        for i in range(nz - k):
            m, w = estimator(P[i], P[i + k], center_b, **est_kw)
            pairs.append((i, i + k, m, w / k))          # longer offsets: more anatomy change
    params, info = solve_trajectory(nz, pairs, smooth=smooth, huber=huber, dims=dims, ridge=(rot_ridge, 0, 0))
    # per-plane confidence: mean weight of the offset-1 pairs touching the plane
    wz = np.zeros(nz)
    cnt = np.zeros(nz)
    for (i, j, _, w) in pairs:
        if j - i == 1:
            wz[[i, j]] += w
            cnt[[i, j]] += 1
    return params, wz / np.maximum(cnt, 1), info


# ---------------------------------------------------------------------------------------------
# methods
# ---------------------------------------------------------------------------------------------
@register_method("none")
def m_none(stack, **_):
    return dict(params=np.zeros((len(stack), 3)), corrected=stack.copy())


@register_method("pipeline", threads=4)
def m_pipeline(stack, threads=4, channel=RFP, **_):
    """Run the exact g5ht-processing stage-1 function."""
    if str(PROCESSING_DIR) not in sys.path:
        sys.path.insert(0, str(PROCESSING_DIR))
    import itk
    from g5ht_processing.confocal import shear_correct as sc

    itk.MultiThreaderBase.SetGlobalMaximumNumberOfThreads(int(threads))
    corrected = sc.shear_correct_volume(stack.copy(), sc._parameter_object())
    corrected = np.clip(corrected, 0, 4095)   # the pipeline clips + casts to uint16 before writing
    # effective translation actually applied, for plotting: register raw plane onto output plane
    P = _prepped(stack, channel, 2, 1.0, "sqrt")
    Q = _prepped(corrected, channel, 2, 1.0, "sqrt")
    shifts = np.array([phase_corr(Q[z], P[z], max_shift=60)[0] * 2 for z in range(len(P))])
    params = np.column_stack([np.zeros(len(P)), shifts])
    return dict(corrected=corrected, params=params,
                info={"note": "params = translation estimated from raw vs pipeline output (rotation not shown)"})


@register_method("elastix_chain", preset="pipeline", threads=4)
def m_elastix_chain(stack, channel=RFP, preset="pipeline", fallback="cog", threads=4, **_):
    """Pipeline chain re-implemented: fixed = already-corrected neighbour, moving = raw plane.

    Unlike the pipeline, records the transform, NCC weight and which planes failed.
    """
    import itk

    from .pairwise import elastix_params, elastix_parameter_object

    nz, _, h, w = stack.shape
    center = ((h - 1) / 2, (w - 1) / 2)
    anchor = brightest_plane(stack, channel)
    out = stack[:, channel].copy()
    params = np.zeros((nz, 3))
    weights = np.ones(nz)
    failed = []

    def reg(fixed, moving):
        for pre in (preset, fallback):
            try:
                _, tpo = itk.elastix_registration_method(
                    itk.image_from_array(np.ascontiguousarray(fixed)),
                    itk.image_from_array(np.ascontiguousarray(moving)),
                    parameter_object=elastix_parameter_object(pre), number_of_threads=threads,
                    log_to_console=False)
                return elastix_params(tpo, center)
            except Exception:
                continue
        return None

    order = list(range(anchor - 1, -1, -1)) + list(range(anchor + 1, nz))
    for i in order:
        nb = i + 1 if i < anchor else i - 1
        p = reg(out[nb], stack[i, channel])
        if p is None:
            failed.append(i)
            continue
        params[i] = p
        out[i] = warp_rigid(stack[i, channel], p, center)
        weights[i] = max(ncc(out[nb], out[i], signal_mask(out[nb])), 0)
    return dict(params=params, center=center, weights=weights, info={"anchor": anchor, "failed": failed})


@register_method("pc_chain", bin=2, sigma=1.0, compress="sqrt", max_shift=40)
def m_pc_chain(stack, channel=RFP, bin=2, sigma=1.0, compress="sqrt", max_shift=40, **_):
    P = _prepped(stack, channel, bin, sigma, compress)
    anchor = brightest_plane(stack, channel)
    p, w = chain(len(P), anchor, lambda i, j: pc_pair(P[i], P[j], max_shift=max_shift / bin))
    p = scale_params(p, bin)
    return dict(params=p - p.mean(0), weights=w, info={"anchor": anchor})


@register_method("pc_ls", bin=2, sigma=1.0, compress="sqrt", offsets=(1, 2, 3), smooth=0.5, huber=1.5,
                 max_shift=40, whiten=0.8)
def m_pc_ls(stack, channel=RFP, bin=2, sigma=1.0, compress="sqrt", offsets=(1, 2, 3), smooth=0.5, huber=1.5,
            max_shift=40, whiten=0.8, **_):
    P = _prepped(stack, channel, bin, sigma, compress)
    p, wz, info = pairwise_ls(P, None, pc_pair, offsets, dict(max_shift=max_shift / bin, whiten=whiten),
                              smooth, huber, dims=(1, 2))
    return dict(params=scale_params(p, bin), weights=wz, info=info)


@register_method("ecc_ls", bin=2, sigma=1.0, compress="sqrt", offsets=(1, 2), smooth=0.5, huber=1.5,
                 max_shift=40, rot_ridge=ROT_RIDGE)
def m_ecc_ls(stack, channel=RFP, bin=2, sigma=1.0, compress="sqrt", offsets=(1, 2), smooth=0.5, huber=1.5,
             max_shift=40, rot_ridge=ROT_RIDGE, **_):
    P = _prepped(stack, channel, bin, sigma, compress)
    center = worm_center(stack, channel)
    p, wz, info = pairwise_ls(P, _binned_center(center, bin), ESTIMATORS["ecc"], offsets,
                              dict(max_shift=max_shift / bin), smooth, huber, dims=(0, 1, 2), rot_ridge=rot_ridge)
    return dict(params=scale_params(p, bin), center=center, weights=wz, info=info)


@register_method("elastix_ls", bin=1, sigma=0.0, compress=None, offsets=(1, 2), smooth=0.5, huber=1.5,
                 preset="pipeline", threads=4, rot_ridge=ROT_RIDGE)
def m_elastix_ls(stack, channel=RFP, bin=1, sigma=0.0, compress=None, offsets=(1, 2), smooth=0.5, huber=1.5,
                 preset="pipeline", threads=4, rot_ridge=ROT_RIDGE, **_):
    P = _prepped(stack, channel, bin, sigma, compress) if (bin > 1 or sigma or compress) else stack[:, channel]
    center = worm_center(stack, channel)
    p, wz, info = pairwise_ls(P, _binned_center(center, bin), elastix_pair, offsets,
                              dict(preset=preset, threads=threads), smooth, huber, dims=(0, 1, 2),
                              rot_ridge=rot_ridge)
    return dict(params=scale_params(p, bin), center=center, weights=wz, info=info)


@register_method("pc_template", bin=2, sigma=1.0, compress="sqrt", n_iter=3, z_sigma=1.5, smooth=0.5,
                 max_shift=30, init="pc_ls")
def m_pc_template(stack, channel=RFP, bin=2, sigma=1.0, compress="sqrt", n_iter=3, z_sigma=1.5, smooth=0.5,
                  max_shift=30, init="pc_ls", **_):
    """Register each plane to a leave-one-out, z-Gaussian-weighted mean of its corrected neighbours."""
    P = _prepped(stack, channel, bin, sigma, compress)
    nz = len(P)
    if init:
        p = run_method(init, stack, warp=False, bin=bin, sigma=sigma, compress=compress).params / [1, bin, bin]
    else:
        p = np.zeros((nz, 3))
    zz = np.arange(nz)
    hist = [p.copy()]
    for _ in range(n_iter):
        C = np.stack([warp_rigid(P[z], p[z], (0, 0), order=1) for z in range(nz)])
        target = np.zeros((nz, 3))
        w = np.zeros(nz)
        for z in range(nz):
            g = np.exp(-0.5 * ((zz - z) / z_sigma) ** 2)
            g[z] = 0
            tmpl = np.tensordot(g / g.sum(), C, axes=1)
            m, w[z] = pc_pair(tmpl, P[z], max_shift=max_shift / bin)
            target[z] = m
        p = smooth_absolute(target, w, smooth=smooth, dims=(1, 2))
        hist.append(p.copy())
    return dict(params=scale_params(p, bin), weights=w,
                info={"history": [scale_params(h, bin) for h in hist]})


@register_method("patch_ls", bin=2, sigma=1.0, compress="sqrt", patch=64, step=32, offsets=(1, 2, 3),
                 smooth=1.0, huber=1.5, max_local_shift=12, min_signal=0.25, blend_sigma=1.0, prior=0.3,
                 field_stride=4)
def m_patch_ls(stack, channel=RFP, bin=2, sigma=1.0, compress="sqrt", patch=64, step=32, offsets=(1, 2, 3),
               smooth=1.0, huber=1.5, max_local_shift=12, min_signal=0.25, blend_sigma=1.0, prior=0.3,
               field_stride=4, **_):
    """Piecewise translation: global ``pc_ls`` + per-tile residual trajectories -> smooth shift field.

    ``patch``/``step`` are in binned pixels (64 binned px = 46 um at bin 2). Tiles whose MIP signal
    is below ``min_signal`` x the best tile are skipped; where no tile has support the field falls
    back to the global shift (``prior`` = pseudo-weight of the global estimate in the blend).
    """
    from scipy import ndimage as ndi

    nz, _, H, W = stack.shape
    P = _prepped(stack, channel, bin, sigma, compress)
    g = run_method("pc_ls", stack, warp=False, bin=bin, sigma=sigma, compress=compress, offsets=offsets,
                   smooth=smooth, huber=huber)
    gp = g.params / [1, bin, bin]
    Pg = np.stack([warp_rigid(P[z], gp[z], (0, 0), order=1) for z in range(nz)])
    hb, wb = P.shape[1:]
    ys = list(range(0, max(hb - patch, 0) + 1, step))
    xs = list(range(0, max(wb - patch, 0) + 1, step))
    mip = Pg.max(0)
    sig = np.array([[mip[y:y + patch, x:x + patch].mean() for x in xs] for y in ys])
    keep = sig >= min_signal * sig.max()
    loc = np.zeros((nz, 2, len(ys), len(xs)))
    conf = np.zeros((nz, len(ys), len(xs)))
    for a, y in enumerate(ys):
        for b, x in enumerate(xs):
            if not keep[a, b]:
                continue
            T = Pg[:, y:y + patch, x:x + patch]
            p, wz, _ = pairwise_ls(T, None, pc_pair, offsets, dict(max_shift=max_local_shift / bin),
                                   smooth, huber, dims=(1, 2))
            loc[:, :, a, b] = p[:, 1:]
            conf[:, a, b] = wz * sig[a, b] / sig.max()
    # normalised-convolution blend of tile residuals (global residual = 0 has weight ``prior``)
    num = np.stack([ndi.gaussian_filter(loc[:, d] * conf, (0, blend_sigma, blend_sigma)) for d in range(2)], 1)
    den = ndi.gaussian_filter(conf, (0, blend_sigma, blend_sigma))[:, None] + prior
    resid_grid = num / den                                             # (nz, 2, ny, nx) binned px
    # sample the grid at full-res field positions; tile centre (a, b) sits at binned (y_a + patch/2)
    fy = np.arange(0, H, field_stride)
    fx = np.arange(0, W, field_stride)
    gy = ((fy - (bin - 1) / 2) / bin - patch / 2) / step
    gx = ((fx - (bin - 1) / 2) / bin - patch / 2) / step
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    center = ((H - 1) / 2, (W - 1) / 2)
    field = np.zeros((nz, 2, len(fy), len(fx)), np.float32)
    for z in range(nz):
        glob_f = rigid_to_field(g.params[z], center, H, W, field_stride)
        for d in range(2):
            r = ndi.map_coordinates(resid_grid[z, d], [GY, GX], order=1, mode="nearest") * bin
            field[z, d] = glob_f[d] + r
    return dict(params=g.params, field=field, field_stride=field_stride, weights=g.weights,
                info={"tiles_used": int(keep.sum()), "tile_grid": (len(ys), len(xs)), "tile_keep": keep,
                      "tile_shift_px": loc * bin, "tile_conf": conf})
