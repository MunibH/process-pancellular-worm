"""Named elastix parameter presets.

A preset is a list of parameter maps (``dict[str, list[str]]``), applied in order (each stage is
initialized with the previous one).

* ``baseline_unit`` reproduces the original ``reg.register`` exactly (elastix defaults: MI, 2048
  samples, 256 iterations, rigid/affine/B-spline 128-64-32, each with 4 resolutions, **unit voxel
  spacing**, no deformation penalty). It is kept only as a reference: it matches the on-disk
  ``registered_elastix`` volumes made before the voxel size was fixed.
* ``baseline`` is the same recipe at the **physical** voxel size (0.36 x 0.36 x 1.08 um). The
  B-spline grids are 128/64/32 x 0.36 um (the same in-plane grids as before, in um), which in z
  is 1/3 as many slices, because the voxel is 3x longer there.

The other presets address the failure modes found in the audit:

* **cost function**: fixed and moving are the same RFP channel, so normalized correlation
  (``AdvancedNormalizedCorrelation``) is a tighter criterion than Mattes MI;
* **regularization**: a ``TransformBendingEnergyPenalty`` term to suppress folding/strain;
* **one multi-level B-spline** (coarse-to-fine grid schedule inside a single stage) instead of three
  independent B-spline stages that each restart a 4-level pyramid;
* **physical spacing** (0.36 x 0.36 x 1.08 um, ``g5ht_common.imaging``) so grid spacings and
  bending energy are in um, and **anisotropy-aware pyramids** (z is downsampled ~3x less than x/y,
  which keeps every pyramid level roughly isotropic in um);
* **more samples / iterations** at the B-spline level (2048 samples cannot constrain ~10^4 control
  point parameters).

Grid sizes in preset names are in um: ``g4`` = 4 um = 11 px in x/y and 3.7 slices in z.

Flavor suffixes (combinable, on any preset):

* ``_iso``: register on volumes upsampled 3x in z to 0.36 um isotropic voxels (the old
  ``ndi.zoom`` idea), then apply the transform to the original-resolution volume. Pyramids are
  isotropic.
* ``_mask``: mask-aware. A stage-0 registration of the smoothed signed-distance maps of the two
  worm masks (MSD; rigid -> affine -> B-spline 16 um) initializes the preset's intensity stages,
  so the worm outlines are aligned before the RFP texture is.
* ``_lm<w>`` (e.g. ``ncc_g4_be0_lm0.1``): landmark-constrained. Every stage gets an extra
  ``CorrespondingPointsEuclideanDistanceMetric`` term with weight ``w``, pulling each fixed-frame
  landmark onto its moving-frame counterpart (mean distance in um). It is a soft correspondence
  penalty, not a constraint on landmark spacing; the B-spline + bending energy keep the deformation
  free. The point sets are passed to ``register_volume(fixed_points_xyz=..., moving_points_xyz=...)``
  (see :mod:`registration.landmarks`). Must come last in the name.

``preset_maps(name)`` returns the maps; ``write_parameter_files`` exports them as elastix ``.txt``
files (``resources/elastix_presets/<preset>/``) for use with the elastix CLI.
"""
from __future__ import annotations

import os
import re

# Pyramid factors (x, y, z) per level, coarse -> fine. The voxel is 3x longer in z than in x/y, so
# z is downsampled ~3x less, keeping each level roughly isotropic in um (e.g. 8x8x2 = 2.9x2.9x2.2 um).
PYR3 = ["4", "4", "1", "2", "2", "1", "1", "1", "1"]
PYR4 = ["8", "8", "2", "4", "4", "1", "2", "2", "1", "1", "1", "1"]
# Isotropic schedules for ``_iso`` (the voxels are already isotropic after z upsampling).
PYR3_ISO = ["4", "4", "4", "2", "2", "2", "1", "1", "1"]
PYR4_ISO = ["8", "8", "8", "4", "4", "4", "2", "2", "2", "1", "1", "1"]
FLAVORS = ("_iso", "_mask")
LANDMARK_METRIC = "CorrespondingPointsEuclideanDistanceMetric"
_LM = re.compile(r"_lm([\d.]+(?:e-?\d+)?)$")


def split_landmark_weight(name):
    """``'ncc_g4_be0_lm0.1'`` -> ``('ncc_g4_be0', 0.1)``; ``(name, None)`` without ``_lm<w>``."""
    m = _LM.search(name)
    return (name[: m.start()], float(m.group(1))) if m else (name, None)


def add_landmark_metric(maps, weight):
    """Return copies of ``maps`` with a corresponding-points term of ``weight`` added to every stage."""
    out = []
    for m in maps:
        m = {k: list(v) for k, v in m.items()}
        metrics = [x for x in m["Metric"] if x != LANDMARK_METRIC]
        weights = [m.get(f"Metric{i}Weight", ["1.0"])[0] for i in range(len(metrics))]
        for k in [k for k in m if re.fullmatch(r"Metric\d+Weight", k)]:
            m.pop(k)
        m["Registration"] = ["MultiMetricMultiResolutionRegistration"]
        m["Metric"] = metrics + [LANDMARK_METRIC]
        for i, w in enumerate(weights + [f"{weight:g}"]):
            m[f"Metric{i}Weight"] = [w]
        out.append(m)
    return out


def maps_use_landmarks(maps):
    """True if any stage of ``maps`` has the corresponding-points metric."""
    return any(LANDMARK_METRIC in m.get("Metric", []) for m in maps)


def _defaults(kind, n_res=4, grid=None):
    """itk-elastix default map (identical to what ``reg.register`` uses)."""
    import itk

    po = itk.ParameterObject.New()
    m = po.GetDefaultParameterMap(kind, n_res, grid) if grid is not None else po.GetDefaultParameterMap(kind, n_res)
    return {k: list(v) for k, v in m.items()}


def _common(m, samples, iters, pyramid):
    m.update({
        "ImageSampler": ["RandomCoordinate"], "NewSamplesEveryIteration": ["true"],
        "NumberOfSpatialSamples": [str(samples)], "MaximumNumberOfIterations": [str(iters)],
        "NumberOfResolutions": [str(len(pyramid) // 3)],
        "FixedImagePyramid": ["FixedSmoothingImagePyramid"], "MovingImagePyramid": ["MovingSmoothingImagePyramid"],
        "FixedImagePyramidSchedule": pyramid, "MovingImagePyramidSchedule": pyramid,
        "WriteResultImage": ["false"], "ResultImagePixelType": ["float"],
    })
    m.pop("ImagePyramidSchedule", None)
    return m


def _linear(kind, metric, samples=4096, iters=500, pyramid=PYR3):
    m = _defaults(kind, 3)
    _common(m, samples, iters, pyramid)
    m["Metric"] = [metric]
    if metric == "AdvancedMattesMutualInformation":
        m["NumberOfHistogramBins"] = ["32"]
    return m


def _bspline(metric, grid_um, penalty, samples=8192, iters=1000, pyramid=PYR4, schedule=("8", "4", "2", "1")):
    m = _defaults("bspline", 4, float(grid_um))
    _common(m, samples, iters, pyramid)
    m["FinalGridSpacingInPhysicalUnits"] = [f"{float(grid_um):.3f}"]
    m["GridSpacingSchedule"] = list(schedule)
    if penalty > 0:
        m["Registration"] = ["MultiMetricMultiResolutionRegistration"]
        m["Metric"] = [metric, "TransformBendingEnergyPenalty"]
        m["Metric0Weight"] = ["1.0"]
        m["Metric1Weight"] = [f"{penalty:g}"]
    else:
        m["Registration"] = ["MultiResolutionRegistration"]
        m["Metric"] = [metric]
        for k in ("Metric0Weight", "Metric1Weight"):
            m.pop(k, None)
    if metric == "AdvancedMattesMutualInformation":
        m["NumberOfHistogramBins"] = ["32"]
    return m


NCC, MI, MSD = "AdvancedNormalizedCorrelation", "AdvancedMattesMutualInformation", "AdvancedMeanSquares"


_TUNABLE = re.compile(r"(ncc|mi|msd)_g([\d.]+)_be([\d.e-]+)(_fast|_xfast|_nonlin)?")


def parse_preset(name):
    """Split a preset name into ``(base, flags)`` without building any map (no itk needed).

    ``flags`` is a subset of {"iso", "mask", "lm<w>"}. Repeated suffixes are allowed, so
    ``@best_iso`` still parses when ``@best`` is already an ``_iso`` preset.

    Raises:
        KeyError: if the base name is not a known preset.
    """
    flags, base = set(), name
    base, lm = split_landmark_weight(base)
    if lm is not None:
        flags.add(f"lm{lm:g}")
    while base.endswith(FLAVORS):
        suf = next(f for f in FLAVORS if base.endswith(f))
        flags.add(suf[1:])
        base = base[: -len(suf)]
    if base not in ("baseline", "baseline_unit", "affine_only") and not _TUNABLE.fullmatch(base):
        raise KeyError(f"unknown preset {name!r}")
    if "iso" in flags and base == "baseline_unit":
        raise KeyError(f"{name!r}: baseline_unit is unit spacing; use baseline_iso")
    return base, frozenset(flags)


def validate_preset(value):
    """Check a ``--reg-preset`` value: a preset, a chain ``p1>p2>...`` or ``auto``. Raises KeyError."""
    if value == "auto":
        return value
    for p in value.split(">"):
        parse_preset(p)
    return value


def _baseline():
    """``reg.register``'s recipe; B-spline grids 128/64/32 x 0.36 um (= the old voxel grids in-plane)."""
    from .data import DEFAULT_SPACING_XYZ

    XY_PIXEL_UM = DEFAULT_SPACING_XYZ[0]
    maps = [_defaults("rigid", 4), _defaults("affine", 4)]
    for g in (128, 64, 32):
        m = _defaults("bspline", 4, g * XY_PIXEL_UM)
        m["FinalGridSpacingInPhysicalUnits"] = [f"{g * XY_PIXEL_UM:.3f}"]
        maps.append(m)
    return maps


def mask_stage_maps(iso=False):
    """Stage 0 of ``_mask`` presets: align the smoothed signed-distance maps of the worm masks."""
    pyr3, pyr4 = (PYR3_ISO, PYR4_ISO) if iso else (PYR3, PYR4)
    return [_linear("rigid", MSD, iters=300, pyramid=pyr3), _linear("affine", MSD, iters=300, pyramid=pyr3),
            _bspline(MSD, 16, 1.0, samples=4096, iters=300, pyramid=pyr4)]


def preset_maps(name):
    """Return the list of parameter maps for preset ``name`` (intensity stages only).

    Grammar for the tunable family: ``<metric>_g<grid_um>_be<penalty>[_fast|_nonlin]`` with metric in
    {ncc, mi, msd}, e.g. ``ncc_g16_be0.05``. ``_fast`` halves the iterations, ``_xfast`` also halves
    the samples (~0.3x the B-spline cost); ``_nonlin`` skips
    the rigid/affine stages (used for warm-started members in the hierarchical strategy). Any name
    may end in ``_iso`` and/or ``_mask`` (see the module docstring); the ``_mask`` stage 0 comes
    from :func:`mask_stage_maps` and is run by ``register_volume``.
    """
    stem, lm = split_landmark_weight(name)
    if lm is not None:
        return add_landmark_metric(preset_maps(stem), lm)
    base, flags = parse_preset(name)
    iso = "iso" in flags
    if base == "baseline_unit":
        return [_defaults("rigid", 4), _defaults("affine", 4)] + [_defaults("bspline", 4, float(g)) for g in (128, 64, 32)]
    if base == "baseline":
        return _baseline()
    pyr3, pyr4 = (PYR3_ISO, PYR4_ISO) if iso else (PYR3, PYR4)
    if base == "affine_only":
        return [_linear("rigid", NCC, pyramid=pyr3), _linear("affine", NCC, pyramid=pyr3)]
    m = _TUNABLE.fullmatch(base)
    metric = {"ncc": NCC, "mi": MI, "msd": MSD}[m.group(1)]
    grid, pen, flavor = float(m.group(2)), float(m.group(3)), m.group(4) or ""
    # (samples, iterations) of the linear stages and of the B-spline stage
    (lin_s, lin_it), (b_s, b_it) = {"_fast": ((4096, 250), (8192, 500)),
                                    "_xfast": ((2048, 200), (4096, 300))}.get(flavor, ((4096, 500), (8192, 1000)))
    bs = _bspline(metric, grid, pen, samples=b_s, iters=b_it, pyramid=pyr4)
    if flavor == "_nonlin":
        return [bs]
    return [_linear("rigid", metric, samples=lin_s, iters=lin_it, pyramid=pyr3),
            _linear("affine", metric, samples=lin_s, iters=lin_it, pyramid=pyr3), bs]


# Presets evaluated by default in the benchmark sweep (grid in um at 0.36 x 0.36 x 1.08 um voxels).
# The earlier sweep (run with a wrong 0.77 um pixel) found: NCC > MI/MSD, a single multi-level
# B-spline stage, unpenalized fine grids fold on a few frames, and bending-energy weights of 1-10
# are needed at fine grids. The grid range here spans the same ~8-40 px in-plane as that sweep.
SWEEP = ["baseline_unit", "baseline", "baseline_iso", "affine_only", "mi_g6_be0", "msd_g6_be1",
         "ncc_g16_be0", "ncc_g10_be0", "ncc_g8_be0", "ncc_g6_be0", "ncc_g4_be0", "ncc_g3_be0",
         "ncc_g6_be1", "ncc_g6_be3", "ncc_g6_be10",
         "ncc_g4_be1", "ncc_g4_be3", "ncc_g4_be10",
         "ncc_g3_be3", "ncc_g3_be10",
         "ncc_g6_be3_iso", "ncc_g6_be3_mask"]
# Cheaper variants for whole recordings (~1200 volumes): the runtime/accuracy trade-off.
FAST_SWEEP = ["ncc_g6_be3_fast", "ncc_g6_be3_xfast", "ncc_g8_be3_fast", "ncc_g8_be3_xfast",
              "ncc_g10_be1_xfast", "ncc_g10_be0_xfast", "ncc_g6_be10_xfast",
              "ncc_g4_be0_xfast", "ncc_g6_be0_xfast", "ncc_g4_be1_xfast", "ncc_g4_be10_xfast"]
SWEEP = SWEEP + FAST_SWEEP

# Per-frame fallback chains ``p1>p2>...`` (first preset whose result does not fold) that the
# benchmark's ``aggregate`` evaluates from the SWEEP rows; chains with missing presets are skipped.
FALLBACK_CHAINS = ["ncc_g4_be0>ncc_g8_be0", "ncc_g6_be0>ncc_g10_be0", "ncc_g4_be0>ncc_g6_be0>ncc_g10_be0",
                   "ncc_g4_be1>ncc_g4_be10", "ncc_g4_be3>ncc_g4_be10", "ncc_g6_be1>ncc_g6_be10",
                   "ncc_g6_be3>ncc_g6_be10", "ncc_g3_be3>ncc_g3_be10",
                   # fast chains for whole recordings
                   "ncc_g4_be0_xfast>ncc_g6_be0_xfast>ncc_g10_be0_xfast", "ncc_g6_be0_xfast>ncc_g10_be0_xfast",
                   "ncc_g4_be1_xfast>ncc_g4_be10_xfast"]


def uses_physical_spacing(name):
    """Only ``baseline_unit`` (the original ``reg.register``) uses unit spacing; every other preset uses um."""
    return parse_preset(name)[0] != "baseline_unit"


def write_parameter_files(name, out_root=None, threads=None):
    """Write preset ``name`` as elastix ``.txt`` files ``<out_root>/<name>/<i>_<transform>.txt``.

    Only the intensity stages are written; the ``_mask`` stage 0 registers signed-distance maps
    (see :func:`mask_stage_maps`), and ``_iso`` needs z-upsampled input images.

    Returns:
        list[str]: written file paths (pass them to ``elastix -p f1 -p f2 ...`` in order).
    """
    if out_root is None:
        from ..common.paths import RESOURCES_DIR

        out_root = os.path.join(RESOURCES_DIR, "elastix_presets")
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=True)
    paths = []
    for i, m in enumerate(preset_maps(name)):
        if threads:
            m = {**m, "MaximumNumberOfThreads": [str(threads)]}
        p = os.path.join(d, f"{i}_{m['Transform'][0]}.txt")
        with open(p, "w") as f:
            f.write(f"// g5ht preset '{name}', stage {i}\n")
            for k in sorted(m):
                vals = " ".join(v if _is_number(v) else f'"{v}"' for v in m[k])
                f.write(f"({k} {vals})\n")
        paths.append(p)
    return paths


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False
