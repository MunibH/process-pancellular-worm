"""Modular elastix registration of one (Z, 2, Y, X) volume to a fixed volume.

The transform is estimated on the structural RFP channel inside the worm masks and applied to both
channels with transformix (the same scheme as ``reg.register``).

Example::

    from registration.data import DEFAULT_SPACING_XYZ   # (0.36, 0.36, 1.08) um
    from registration.elastix_register import register_volume
    res = register_volume(fixed, moving, fixed_mask, moving_mask, preset="ncc_g6_be3",
                          spacing_xyz=DEFAULT_SPACING_XYZ, threads=8)
    res.registered          # (Z, 2, Y, X) float32, clipped to [0, 4095]
    res.transform           # itk.ParameterObject (pass as `initial_transform` to warm-start)
    res.moving_mask_reg     # (Z, Y, X) bool: the moving worm mask carried through the same transform

Flavors (see ``elastix_presets``): ``_iso`` estimates the transform on volumes upsampled 3x in z
(0.36 um isotropic) and applies it to the original-resolution volume; ``_mask`` first aligns the
worm masks' signed-distance maps and starts the intensity stages from that transform.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .elastix_presets import mask_stage_maps, parse_preset, preset_maps, uses_physical_spacing

GFP, RFP = 0, 1


@dataclass
class RegResult:
    """Output of :func:`register_volume`."""

    registered: np.ndarray            # (Z, 2, Y, X) float32
    transform: object                 # itk.ParameterObject (full chain, incl. any initial transform)
    runtime_s: float
    det_jacobian: np.ndarray | None = None   # (Z, Y, X)
    displacement: np.ndarray | None = None   # (Z, Y, X, 3) in voxels, (dx, dy, dz)
    info: dict = field(default_factory=dict)
    moving_mask_reg: np.ndarray | None = None  # (Z, Y, X) bool, moving mask in the fixed frame


def set_threads(n):
    """Limit ITK's global thread pool (elastix and transformix) to ``n`` threads."""
    import itk

    n = int(n)
    itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(n)
    itk.MultiThreaderBase.SetGlobalMaximumNumberOfThreads(n)


def default_threads():
    """``$SLURM_CPUS_PER_TASK`` if set, else 4 (a polite default for shared login nodes)."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def _image(arr, spacing_xyz, pixel=np.float32, origin_xyz=None):
    import itk

    img = itk.image_from_array(np.ascontiguousarray(arr.astype(pixel)))
    if spacing_xyz is not None:
        img.SetSpacing([float(s) for s in spacing_xyz])
    if origin_xyz is not None:
        img.SetOrigin([float(o) for o in origin_xyz])
    return img


def _mask_zyx(mask, nz):
    """(Y, X) masks are broadcast through z; (Z, Y, X) masks are used as they are."""
    m = np.asarray(mask).astype(bool)
    return m if m.ndim == 3 else np.broadcast_to(m, (nz,) + m.shape)


def _with_params(transform, **params):
    """Copy of a transform chain with ``params`` (key -> list[str]) set in every map."""
    import itk

    out = itk.ParameterObject.New()
    for i in range(transform.GetNumberOfParameterMaps()):
        m = dict(transform.GetParameterMap(i))
        m.update({k: tuple(v) for k, v in params.items()})
        out.AddParameterMap(m)
    return out


def output_grid_params(shape_zyx, spacing_xyz, origin_xyz=(0.0, 0.0, 0.0)):
    """Transformix output-grid parameters (Size/Spacing/Origin) for a (Z, Y, X) volume."""
    sp = spacing_xyz if spacing_xyz is not None else (1.0, 1.0, 1.0)
    return {"Size": [str(int(n)) for n in shape_zyx[::-1]], "Spacing": [f"{float(v):.6f}" for v in sp],
            "Origin": [f"{float(v):.6f}" for v in origin_xyz]}


def iso_upsample(vol_zyx, spacing_xyz, order=3):
    """Upsample a (Z, Y, X) volume in z to the in-plane voxel size (``ndi.zoom``, ``grid_mode``).

    Returns:
        tuple: (upsampled volume, iso spacing (x, y, z), z origin) -- the origin is chosen so that
        the upsampled voxels sit at the same physical positions as the original slab they came
        from (original voxel k covers [k - 0.5, k + 0.5] * dz).
    """
    f = int(round(spacing_xyz[2] / spacing_xyz[0]))
    up = ndi.zoom(vol_zyx.astype(np.float32), (f, 1, 1), order=order, grid_mode=True, mode="nearest")
    dz = spacing_xyz[2] / f
    return up, (spacing_xyz[0], spacing_xyz[1], dz), (0.5 / f - 0.5) * spacing_xyz[2]


def signed_distance(mask_yx, spacing_xy=(1.0, 1.0), clip_um=20.0, sigma_px=2.0):
    """Smoothed, clipped signed distance (um; > 0 inside the worm) of a (Y, X) or (Z, Y, X) mask.

    Distances are computed per z-slice (in-plane), which is all a 2D worm mask carries.
    """
    m = np.asarray(mask_yx).astype(bool)
    samp = (spacing_xy[1], spacing_xy[0])
    if m.ndim == 2:
        d = ndi.distance_transform_edt(m, sampling=samp) - ndi.distance_transform_edt(~m, sampling=samp)
        return ndi.gaussian_filter(np.clip(d, -clip_um, clip_um), sigma_px).astype(np.float32)
    return np.stack([signed_distance(s, spacing_xy, clip_um, sigma_px) for s in m])


def to_parameter_object(maps, threads=None):
    """Build an ``itk.ParameterObject`` from a list of ``dict[str, list[str]]`` maps."""
    import itk

    po = itk.ParameterObject.New()
    for m in maps:
        m = dict(m)
        if threads:
            m["MaximumNumberOfThreads"] = [str(threads)]
        po.AddParameterMap({k: tuple(v) for k, v in m.items()})
    return po


def concat_transforms(*objs):
    """Concatenate ParameterObjects into one transform chain (applied in elastix compose order)."""
    import itk

    out = itk.ParameterObject.New()
    for o in objs:
        for i in range(o.GetNumberOfParameterMaps()):
            out.AddParameterMap(o.GetParameterMap(i))
    return out


def apply_transform(volume, transform, spacing_xyz=None, channels=(GFP, RFP)):
    """Apply a transform chain to the given channels of a (Z, C, Y, X) volume with transformix."""
    import itk

    out = np.zeros(volume.shape, np.float32)
    for c in channels:
        res = itk.transformix_filter(_image(volume[:, c], spacing_xyz), transform)
        out[:, c] = np.clip(itk.array_from_image(res), 0, 4095)
    return out


def deformation_diagnostics(transform, shape_zyx, spacing_xyz=None):
    """Return ``(det_jacobian (Z,Y,X), displacement (Z,Y,X,3) in voxels)`` of a transform chain."""
    import itk

    ref = _image(np.zeros(shape_zyx, np.float32), spacing_xyz)
    f = itk.TransformixFilter.New(ref)
    f.SetTransformParameterObject(transform)
    f.ComputeDeformationFieldOn()
    f.Update()
    disp = itk.array_from_image(f.GetOutputDeformationField()).astype(np.float32)  # physical units
    det = itk.array_from_image(f.ComputeSpatialJacobianDeterminantImage()).astype(np.float32)
    sp = np.asarray(spacing_xyz if spacing_xyz is not None else (1, 1, 1), np.float32)
    return det, disp / sp


def register_volume(fixed, moving, fixed_mask_yx, moving_mask_yx, preset="baseline", *,
                    spacing_xyz=None, threads=None, initial_transform=None, maps=None,
                    diagnostics=True, warp_mask=True, log_to_console=False):
    """Register ``moving`` to ``fixed`` (both (Z, 2, Y, X)) using RFP; apply to both channels.

    Args:
        fixed, moving: (Z, 2, Y, X) volumes (GFP, RFP).
        fixed_mask_yx, moving_mask_yx: (Y, X) worm masks (broadcast through z) or (Z, Y, X) masks.
        preset: name from :mod:`registration.elastix_presets` (ignored if ``maps`` given), incl.
            the ``_iso`` / ``_mask`` flavors.
        spacing_xyz: voxel size (x, y, z) in um; ``None`` = :data:`registration.data.DEFAULT_SPACING_XYZ`
            (0.36, 0.36, 1.08). Ignored (unit spacing) for ``baseline_unit``, which reproduces the
            original ``reg.register``.
        threads: ITK/elastix thread count (default: ``$SLURM_CPUS_PER_TASK`` or 4).
        initial_transform: ParameterObject used as the starting transform (warm start).
        maps: explicit list of parameter-map dicts, overriding ``preset``.
        diagnostics: also compute the Jacobian determinant and displacement field.
        warp_mask: also carry the moving mask through the transform (nearest neighbour) ->
            ``RegResult.moving_mask_reg``.

    Returns:
        RegResult
    """
    import itk

    threads = threads or default_threads()
    set_threads(threads)
    if spacing_xyz is None:
        from .data import DEFAULT_SPACING_XYZ
        spacing_xyz = DEFAULT_SPACING_XYZ
    flags = frozenset()
    if maps is None:
        maps = preset_maps(preset)
        flags = parse_preset(preset)[1]
        if not uses_physical_spacing(preset):
            spacing_xyz = None
    iso = "iso" in flags and spacing_xyz is not None
    po = to_parameter_object(maps, threads)
    nz = fixed.shape[0]
    shape_zyx = fixed.shape[:1] + fixed.shape[2:]

    t0 = time.time()
    # Images elastix sees: the original grid, or (``_iso``) the z-upsampled isotropic grid.
    if iso:
        f_rfp, est_sp, z0 = iso_upsample(fixed[:, RFP], spacing_xyz)
        m_rfp, _, _ = iso_upsample(moving[:, RFP], spacing_xyz)
        est_origin = (0.0, 0.0, z0)
        f_up = int(round(spacing_xyz[2] / spacing_xyz[0]))
        up_mask = lambda mk: np.repeat(_mask_zyx(mk, nz), f_up, axis=0)
        fm_est, mm_est = up_mask(fixed_mask_yx), up_mask(moving_mask_yx)
    else:
        f_rfp, m_rfp, est_sp, est_origin = fixed[:, RFP], moving[:, RFP], spacing_xyz, None
        fm_est, mm_est = _mask_zyx(fixed_mask_yx, nz), _mask_zyx(moving_mask_yx, nz)
    n_est = f_rfp.shape[0]
    img = lambda a, pixel=np.float32: _image(a, est_sp, pixel, est_origin)

    info = {"preset": preset, "threads": threads}
    # ``_mask``: stage 0 aligns the worm outlines (signed-distance maps), then warm-starts the preset.
    if "mask" in flags:
        sp_xy = est_sp[:2] if est_sp is not None else (1.0, 1.0)
        t_m = time.time()
        _, tp0 = itk.elastix_registration_method(
            img(signed_distance(fm_est, sp_xy)), img(signed_distance(mm_est, sp_xy)),
            parameter_object=to_parameter_object(mask_stage_maps(iso), threads),
            log_to_console=log_to_console,
            **({"initial_transform_parameter_object": initial_transform} if initial_transform is not None else {}))
        initial_transform = tp0
        info["mask_stage_s"] = time.time() - t_m

    kw = dict(fixed_mask=img(fm_est.astype(np.uint8), np.uint8),
              moving_mask=img(mm_est.astype(np.uint8), np.uint8),
              log_to_console=log_to_console)
    # NB: do not pass number_of_threads= here -- with B-spline transforms it segfaults in
    # itk-elastix 5.4.5. Threads are limited by set_threads() + MaximumNumberOfThreads instead.
    if initial_transform is not None:
        kw["initial_transform_parameter_object"] = initial_transform
    _, tp = itk.elastix_registration_method(img(f_rfp), img(m_rfp), parameter_object=po, **kw)
    # itk-elastix already prepends the initial transform's maps to `tp` (verified), so `tp` is the
    # full chain; concatenating the initial transform again would apply it twice.
    # The output grid is always the original (Z, Y, X) grid, also for ``_iso`` (no downsampling step).
    chain = _with_params(tp, **output_grid_params(shape_zyx, spacing_xyz)) if iso else tp
    registered = apply_transform(moving, chain, spacing_xyz)
    runtime = time.time() - t0

    mask_reg = None
    if warp_mask:
        nn = _with_params(chain, FinalBSplineInterpolationOrder=["0"])
        res = itk.transformix_filter(_image(_mask_zyx(moving_mask_yx, nz).astype(np.float32), spacing_xyz), nn)
        mask_reg = itk.array_from_image(res) > 0.5
    det = disp = None
    if diagnostics:
        det, disp = deformation_diagnostics(chain, shape_zyx, spacing_xyz)
    info["n_est_slices"] = n_est
    return RegResult(registered, chain, runtime, det, disp, info, mask_reg)
