

"""Fine-tuning registration pipeline for the g5ht (C. elegans serotonin sensor) data.

The volumes in ``registered_elastix/`` have already been coarsely aligned to a fixed
reference frame.  Residual non-rigid mismatch remains in some regions.  This
script applies WHOLISTIC patch-wise optical-flow registration to fine-tune each
volume against the fixed reference (``fixed.tif``), restricting the motion
estimation to the worm region using the provided masks.

Unlike the original ND2-based pipeline (``src/wholistic_registration/core/main_function.py``)
this script:
  * reads an already-registered TIFF series instead of an ND2 file,
  * uses an explicit, fixed reference volume (no auto reference picking),
  * drives the motion estimation from the structural (red) channel, and
  * restricts registration to the worm region using the supplied masks.

It builds directly on the validated core primitives in
``wholistic_registration.utils`` (``calFlow3d_Wei_v1.getMotion`` /
``correctMotion``, ``preprocess.getSmPnltNormFctr``, ``mask.getMask``).

brief details on patch-wise optical flow registration:
  * divides the volume into overlapping patches,
  * estimates 3D motion for each patch using optical flow,
  * aggregates the patch-wise motion fields into a global motion field,
  * applies the global motion field to warp the moving volume, ensuring alignment with the fixed reference.
  
more details on aggregation of patch-wise motion fields into a global motion field:
  * overlapping patches provide multiple motion estimates for each voxel,
  * these estimates are combined, by weighted averaging,
  * the resulting global motion field represents the best estimate of motion for each voxel,
  * this global motion field is then used to warp the moving volume, ensuring alignment with the fixed reference.

Voxel size and z ratio
----------------------
g5ht voxels are 0.36 x 0.36 x 1.08 um (x, y, z; ``g5ht_common/imaging.py``), so WHOLISTIC's
``zRatio`` (= dz/dx) is 1.08 / 0.36 = 3.0. Do not derive it from the ND2 metadata pixel size
(0.7715 um), which is wrong for these recordings.

Presets
-------
``--preset`` sets the tunable options; any explicit flag overrides the preset value.

    recommended  benchmarked settings: smooth penalty 0.2, z ratio 3.0, the fixed-frame
                 worm mask for the moving volume (``--moving-mask fixed``) and fold repair
                 (``--fold-repair 40``) so the deformation never folds (det J <= 0)
    warped-mask  ``recommended`` but with the moving worm mask carried through elastix's own
                 transform (``--moving-mask warped``: ``registered_elastix_masks/<i>.tif``, written by
                 ``reg.py``); falls back to the fixed mask where that file is missing
    legacy       the original production settings (``--moving-mask own``, no fold repair);
                 folds on ~2% of worm voxels
    auto         (default) the dataset's benchmark selection
                 (``<repo>/registration_evaluation_outputs/<dataset>/selected_wholistic.json``),
                 falling back to ``recommended`` if the dataset was never benchmarked (or with a
                 different voxel size). If the benchmark found that no WHOLISTIC variant improves on
                 elastix beyond what blur alone gives (``best_preset: "none"``), nothing is written
                 and the run exits 0: use ``registered_elastix`` downstream.
                 The selection is only valid for the elastix output it was benchmarked on, so the
                 run stops with an error (exit 2) if that is not the benchmark's elastix selection
                 (``selected_preset.json``; re-run the benchmark) or not the preset ``reg.py``
                 recorded in the ``registered_elastix`` volumes (re-run ``reg.py`` with ``auto``).
                 Volumes registered before ``reg.py`` recorded presets only get a warning.

WHOLISTIC is a refinement of the elastix output, never a replacement: it always reads
``registered_elastix/`` (``--registered-subdir``) and is benchmarked against that input. It
resamples with linear interpolation, which blurs; blur alone raises local NCC, so the benchmark
compares every variant with a blurred copy of its elastix input before selecting it.

GPU
---
WHOLISTIC is only practical on a GPU (CuPy + CUDA). The run stops with an error if no GPU is
usable, unless ``--allow-cpu`` is given (then it is ~10x slower). Set up the environment once with
``uv sync`` in ``wholistic_registration/`` (see ``docs/gpu_setup.md``).

Examples
--------
Run from ``wholistic_registration/`` inside a GPU job (``srun --gpus=1 ...``)::

    uv run --no-sync python wholistic_g5ht.py --dataset <DATASET_DIR> --gpu 0
    uv run --no-sync python wholistic_g5ht.py --dataset <DATASET_DIR> --gpu 0 --limit 10 --verbose
    uv run --no-sync python wholistic_g5ht.py --dataset <DATASET_DIR> --gpu 0 --preset auto
    uv run --no-sync python wholistic_g5ht.py --dataset <DATASET_DIR> --gpu 0 --smooth-penalty 0.2

For whole datasets use the Slurm launcher ``parbatch/launch_wholistic.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from g5ht_common.imaging import VOXEL_SIZE_XYZ_UM, Z_RATIO  # noqa: E402

# The core algorithm primitives. ``wholistic_registration.utils`` transparently
# falls back to NumPy when CuPy/CUDA is unavailable, so this runs on CPU too.
from wholistic_registration.utils import CUPY_AVAILABLE, calFlow3d_Wei_v1
from wholistic_registration.utils import mask as mask_mod
from wholistic_registration.utils import preprocess as prep
from wholistic_registration.utils.registration import transform as ca_transform


# ----------------------------------------------------------------------------
# Presets (see module docstring). Keys are argparse destinations.
# ----------------------------------------------------------------------------
PRESETS = {
    "legacy": {
        "smooth_penalty": 0.08,
        "z_ratio": Z_RATIO,
        "layer": 2,
        "iter": 10,
        "patch_radius": 5,
        "mov_range": 5.0,
        "moving_mask": "own",
        "fold_repair": 0,
    },
}
# Benchmark winner on worm001 (wh:ncc_g6_be1:mfixed,sp0.2,fix40): beats a blurred copy of its elastix input
# on lncc and template sharpness, and never folds (sp 0.08 + fix40 sits at the fold tolerance).
PRESETS["recommended"] = {**PRESETS["legacy"], "smooth_penalty": 0.2, "moving_mask": "fixed", "fold_repair": 40}
PRESETS["warped-mask"] = {**PRESETS["recommended"], "moving_mask": "warped"}

# Option tokens of the registration benchmark (method ``wh:<source>:<opts>``, see
# g5ht-pipeline/registration/wholistic_bridge.py) -> argparse destinations.
_BENCH_KEYS = {
    "sp": "smooth_penalty",
    "zr": "z_ratio",
    "L": "layer",
    "it": "iter",
    "r": "patch_radius",
    "mr": "mov_range",
    "fix": "fold_repair",
}
_FLOAT_KEYS = {"smooth_penalty", "z_ratio", "mov_range"}


def options_from_bench(opts: str) -> dict:
    """Translate a benchmark option string (e.g. ``"mfixed,fix40,sp0.2"``) into option values.

    Tokens: ``sp<f>`` smooth penalty, ``zr<f>`` z ratio, ``L<n>`` pyramid layers, ``it<n>``
    iterations, ``r<n>`` patch radius, ``mr<f>`` max motion update, ``fix<n>`` fold-repair rounds,
    ``mown`` / ``mfixed`` / ``mwarp`` moving mask. Unspecified options take the ``legacy`` preset values (an
    empty string = legacy production settings).

    Returns:
        dict: argparse destination -> value.
    """
    out = dict(PRESETS["legacy"])
    for tok in filter(None, (opts or "").split(",")):
        m = re.fullmatch(r"(sp|zr|L|it|r|mr|fix)([\d.]+)|m(own|fixed|warp)", tok)
        if not m:
            raise ValueError(f"bad WHOLISTIC option {tok!r}")
        if m.group(3):
            out["moving_mask"] = {"warp": "warped"}.get(m.group(3), m.group(3))
        else:
            key = _BENCH_KEYS[m.group(1)]
            out[key] = float(m.group(2)) if key in _FLOAT_KEYS else int(m.group(2))
    return out


class StaleBenchmark(RuntimeError):
    """The benchmark's WHOLISTIC selection does not apply to this dataset's elastix output."""


def _split_bench_method(method: str) -> tuple[str, str]:
    """``wh:<source>:<opts>`` -> ``(source, opts)``; ``source`` may be a chain ``fb:p1>p2>...``.

    Same rule as ``registration.adaptive.split_method`` in g5ht-pipeline.
    """
    rest = method.split(":", 1)[1]
    prefix = ""
    if rest.startswith("fb:"):
        prefix, rest = "fb:", rest[3:]
    source, _, opts = rest.partition(":")
    return prefix + source, opts


def _reg_preset(method: str) -> str:
    """The ``reg.py`` preset string of a benchmark elastix method (``fb:p1>p2`` -> ``p1>p2``)."""
    return method[3:] if method.startswith("fb:") else method


def _auto_preset(dataset: Path) -> tuple[Optional[dict], str, Optional[str]]:
    """Options from the dataset's benchmark selection, or ``recommended`` (with the reason).

    Returns ``(values, reason, elastix_preset)``: ``values`` is None when the benchmark selected
    ``"none"`` (WHOLISTIC does not improve on elastix beyond blur), meaning: do not run WHOLISTIC.
    ``elastix_preset`` is the ``reg.py`` preset the selection was benchmarked on (None when falling
    back to ``recommended``).

    Raises:
        StaleBenchmark: the WHOLISTIC selection was benchmarked on a different elastix method than
            the benchmark's elastix selection (``selected_preset.json``).
    """
    out = REPO_ROOT / "registration_evaluation_outputs" / dataset.name
    sel = out / "selected_wholistic.json"
    fallback = PRESETS["recommended"]
    if not sel.is_file():
        return fallback, f"no benchmark selection ({sel}); using 'recommended'", None
    d = json.loads(sel.read_text())
    vox = d.get("voxel_size_xyz_um")
    if vox is None or not np.allclose(vox, VOXEL_SIZE_XYZ_UM, rtol=1e-3):
        return fallback, (f"WARNING: {sel} was benchmarked with voxel size {vox} um, not "
                          f"{VOXEL_SIZE_XYZ_UM}; ignoring it and using 'recommended'"), None
    el_sel = out / "selected_preset.json"
    elastix = json.loads(el_sel.read_text())["best_preset"] if el_sel.is_file() else None
    if d.get("refines") is None or d["refines"] != elastix:
        raise StaleBenchmark(
            f"{sel} was benchmarked on elastix output {d.get('refines')!r}, but the benchmark's elastix "
            f"selection ({el_sel}) is {elastix!r}, which is what reg.py 'auto' runs. Re-run "
            "g5ht-pipeline/registration/launch_benchmark.py for this dataset, or pass an explicit --preset.")
    best = d["best_preset"]
    if best == "none":
        return None, f"benchmark verdict ({sel}): {d.get('reason', 'no WHOLISTIC variant improves on elastix')}", None
    ranking = {r["method"]: r for r in d.get("ranking", [])}
    if best in ranking and not ranking[best].get("eligible", True):
        return fallback, f"WARNING: no eligible WHOLISTIC variant in {sel}; using 'recommended'", None
    source, opts = _split_bench_method(best)
    return (options_from_bench(opts), f"benchmark selection {best!r} (benchmarked on elastix output {source!r})",
            _reg_preset(source))


def _check_elastix_preset(volumes: list[Path], expected: str) -> None:
    """Check that ``reg.py`` registered ``volumes`` with ``expected`` (the preset in each TIFF).

    Raises:
        StaleBenchmark: some volumes were registered with another preset.
    """
    found: dict = {}
    for v in volumes:
        with tifffile.TiffFile(str(v)) as t:
            info = (t.imagej_metadata or {}).get("Info")
        try:
            preset = json.loads(info).get("g5ht_reg_preset") if info else None
        except ValueError:
            preset = None
        found.setdefault(preset, []).append(v.name)
    wrong = {p: n for p, n in found.items() if p is not None and p != expected}
    if wrong:
        raise StaleBenchmark(
            f"the benchmarked WHOLISTIC settings refine elastix preset {expected!r}, but "
            + "; ".join(f"{len(n)} volume(s) (e.g. {n[0]}) were registered with {p!r}" for p, n in wrong.items())
            + ". Re-run reg.py with 'auto' (parbatch/launch_register.py --force), or pass an explicit --preset.")
    if None in found:
        print(f"[WARN] {len(found[None])} of {len(volumes)} registered_elastix volume(s) do not record their "
              f"elastix preset (registered before reg.py recorded it), so they cannot be checked against the "
              f"benchmarked {expected!r}.", flush=True)
    else:
        print(f"[INFO] all {len(volumes)} input volume(s) were registered with the benchmarked elastix preset "
              f"{expected!r}", flush=True)


def _resolve_preset(args: argparse.Namespace) -> bool:
    """Fill every tunable option left unset on the command line from ``--preset`` (in place).

    Returns False if ``--preset auto`` resolved to "do not run WHOLISTIC".
    """
    args.auto_elastix = None
    if args.preset == "auto":
        values, why, args.auto_elastix = _auto_preset(Path(args.dataset))
        if values is None:
            print(f"[SKIP] {why}. Nothing written; use registered_elastix downstream.", flush=True)
            return False
    else:
        values, why = PRESETS[args.preset], f"preset {args.preset!r}"
    for key, val in values.items():
        if getattr(args, key) is None:
            setattr(args, key, val)
    print(f"[INFO] {why}: " + ", ".join(f"{k}={getattr(args, k)}" for k in values), flush=True)
    return True


def _xp(a):
    """``cupy`` if ``a`` is a CuPy array, else ``numpy``."""
    return sys.modules["cupy"].get_array_module(a) if "cupy" in sys.modules else np


# ----------------------------------------------------------------------------
# Small IO helpers
# ----------------------------------------------------------------------------
def _read_volume(path: Path) -> np.ndarray:
    """Read a (Z, C, Y, X) volume from a TIFF file."""
    vol = tifffile.imread(str(path))
    if vol.ndim != 4:
        raise ValueError(f"Expected a 4D (Z,C,Y,X) volume in {path}, got shape {vol.shape}")
    return vol


def _read_mask_2d(path: Path) -> np.ndarray:
    """Read a 2D (Y, X) boolean mask."""
    m = tifffile.imread(str(path))
    m = np.squeeze(m)
    if m.ndim != 2:
        raise ValueError(f"Expected a 2D (Y,X) mask in {path}, got shape {m.shape}")
    return m.astype(bool)


def _read_mask_3d(path: Path) -> np.ndarray:
    """Read a (Z, Y, X) boolean mask (e.g. ``registered_elastix_masks/<i>.tif``)."""
    m = np.squeeze(tifffile.imread(str(path)))
    if m.ndim != 3:
        raise ValueError(f"Expected a 3D (Z,Y,X) mask in {path}, got shape {m.shape}")
    return m.astype(bool)


def _list_volumes(registered_dir: Path) -> list[Path]:
    """Return the unique ``*.tif``/``*.tiff`` volumes in a directory, sorted by name.

    Args:
        registered_dir (Path): directory of per-volume TIFFs.

    Returns:
        list[Path]: volume paths.
    """
    files = sorted(registered_dir.glob("*.tif")) + sorted(registered_dir.glob("*.tiff"))
    # de-duplicate while keeping order (in case both globs overlap on some FS)
    seen: set[str] = set()
    unique: list[Path] = []
    for f in files:
        if f.name not in seen:
            seen.add(f.name)
            unique.append(f)
    return unique


def _resize_to(volume_zyx: np.ndarray, target_zyx: tuple[int, int, int]) -> np.ndarray:
    """Resize a (Z, Y, X) volume to ``target_zyx`` with linear interpolation."""
    from skimage.transform import resize

    return resize(
        volume_zyx.astype(np.float32),
        target_zyx,
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    ).astype(np.float32)


# ----------------------------------------------------------------------------
# Mask construction
# ----------------------------------------------------------------------------
def _exclusion_mask_xyz(
    worm_mask_yx: Optional[np.ndarray],
    nz: int,
    dat_xyz: Optional[np.ndarray] = None,
    thres_factor: float = 5.0,
    mask_size_range: Optional[list[int]] = None,
    mask_outliers: bool = False,
) -> np.ndarray:
    """Build an (X, Y, Z) boolean *exclusion* mask for the motion estimator.

    In ``getMotion`` a True voxel is **excluded** from the motion computation.
    We therefore exclude everything outside the worm (background) and,
    optionally, bright intensity outliers inside the worm.

    Args:
        worm_mask_yx: (Y, X) boolean worm mask (1 = worm, broadcast through z), a (Z, Y, X)
            mask (e.g. the moving mask warped by elastix), or None.
        nz: number of Z slices to broadcast across.
        dat_xyz: (X, Y, Z) image used for optional intensity-outlier masking.
        thres_factor: z-score threshold for the intensity-outlier mask.
        mask_size_range: connected-component size range for outlier filtering.
        mask_outliers: whether to also exclude bright intensity outliers.

    Returns:
        (X, Y, Z) boolean array; True = excluded from registration.
    """
    if worm_mask_yx is not None and np.ndim(worm_mask_yx) == 3:
        # (Z, Y, X) -> (X, Y, Z)
        exclusion = ~np.ascontiguousarray(np.asarray(worm_mask_yx, bool).transpose(2, 1, 0))
    elif worm_mask_yx is not None:
        # (Y, X) -> (X, Y) -> (X, Y, Z)
        worm_xy = np.ascontiguousarray(worm_mask_yx.T)
        worm_xyz = np.repeat(worm_xy[:, :, np.newaxis], nz, axis=2)
        exclusion = ~worm_xyz
    else:
        # No worm mask: exclude nothing by default (whole volume considered).
        if dat_xyz is None:
            raise ValueError("Either worm_mask_yx or dat_xyz must be provided")
        exclusion = np.zeros(dat_xyz.shape, dtype=bool)

    if mask_outliers and dat_xyz is not None:
        outliers = mask_mod.getMask(dat_xyz, thres_factor)
        if mask_size_range is not None:
            outliers = mask_mod.bwareafilt3_wei(outliers, mask_size_range)
        exclusion = exclusion | np.asarray(outliers, dtype=bool)

    return exclusion


# ----------------------------------------------------------------------------
# Reference preparation (done once for the whole series)
# ----------------------------------------------------------------------------
class Reference:
    """Holds the fixed reference in (X, Y, Z) order and its derived quantities."""

    def __init__(self, dat_ref_xyz: np.ndarray, mask_ref_xyz: np.ndarray, smooth_penalty: float):
        self.dat_ref = dat_ref_xyz
        self.mask_ref = mask_ref_xyz
        self.smooth_penalty = smooth_penalty


def _build_reference(
    fixed_vol: np.ndarray,
    fixed_mask: Optional[np.ndarray],
    *,
    ref_channel: int,
    sensor_channel: int,
    dual_channel: bool,
    k: float,
    function: str,
    target_zyx: tuple[int, int, int],
    base_option: dict,
    thres_factor: float,
    mask_size_range: list[int],
    mask_outliers: bool,
) -> Reference:
    """Prepare the fixed reference image, exclusion mask and smoothness factor."""
    ref_mem = fixed_vol[:, ref_channel].astype(np.float32)  # (Z, Y, X)

    if ref_mem.shape != target_zyx:
        print(
            f"[INFO] Resizing reference from {ref_mem.shape} to moving shape {target_zyx}",
            flush=True,
        )
        ref_mem = _resize_to(ref_mem, target_zyx)

    if dual_channel:
        ref_ca = fixed_vol[:, sensor_channel].astype(np.float32)
        if ref_ca.shape != target_zyx:
            ref_ca = _resize_to(ref_ca, target_zyx)
        ref_combined = ref_mem + ca_transform(ref_ca, k, function)
    else:
        ref_combined = ref_mem

    dat_ref = np.ascontiguousarray(ref_combined.transpose(2, 1, 0))  # (X, Y, Z)

    nz = dat_ref.shape[2]
    mask_ref = _exclusion_mask_xyz(
        fixed_mask,
        nz,
        dat_xyz=dat_ref,
        thres_factor=thres_factor,
        mask_size_range=mask_size_range,
        mask_outliers=mask_outliers,
    )

    # Smoothness penalty normalization uses the (numpy bool) reference mask.
    opt_for_pnlt = {"mask_ref": mask_ref}
    pnlt_factor = prep.getSmPnltNormFctr(dat_ref, opt_for_pnlt)
    smooth_penalty = float(pnlt_factor) * float(base_option["smoothPenalty_raw"])

    return Reference(dat_ref, mask_ref, smooth_penalty)


# ----------------------------------------------------------------------------
# Per-volume registration
# ----------------------------------------------------------------------------
def _register_volume(
    moving_vol: np.ndarray,
    worm_mask: Optional[np.ndarray],
    reference: Reference,
    *,
    ref_channel: int,
    sensor_channel: int,
    dual_channel: bool,
    k: float,
    function: str,
    option: dict,
    thres_factor: float,
    mask_size_range: list[int],
    mask_outliers: bool,
    verbose: bool,
    fold_repair: int = 0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Register a single (Z, C, Y, X) volume to the reference.

    Returns the corrected (green, red) channels in (Z, Y, X) order plus the
    initial and final mean-squared errors.
    """
    mem = moving_vol[:, ref_channel].astype(np.float32)  # (Z, Y, X) structural / red
    ca = moving_vol[:, sensor_channel].astype(np.float32)  # (Z, Y, X) sensor / green

    dat_mem = np.ascontiguousarray(mem.transpose(2, 1, 0))  # (X, Y, Z)
    dat_ca = np.ascontiguousarray(ca.transpose(2, 1, 0))  # (X, Y, Z)

    if dual_channel:
        dat_mov = dat_mem + ca_transform(dat_ca, k, function)
    else:
        dat_mov = dat_mem

    nx, ny, nz = dat_mov.shape

    # Exclusion mask for the moving volume (background + optional outliers).
    mask_mov = _exclusion_mask_xyz(
        worm_mask,
        nz,
        dat_xyz=dat_mov,
        thres_factor=thres_factor,
        mask_size_range=mask_size_range,
        mask_outliers=mask_outliers,
    )

    # Populate the option dict for this frame. getMotion converts the masks to
    # GPU arrays in-place, so we assign fresh numpy arrays every call.
    option["mask_ref"] = reference.mask_ref
    option["mask_mov"] = mask_mov
    option["smoothPenalty"] = reference.smooth_penalty
    option["motion"] = np.zeros([nx, ny, nz, 3], dtype=np.float32)

    motion, _err, _coords, _log = calFlow3d_Wei_v1.getMotion(
        dat_mov, reference.dat_ref, option, verbose=False
    )
    if fold_repair:
        # Remove folding (det J <= 0) by locally smoothing the motion field (see repair_folds).
        # Runs on the GPU when CuPy is available (getMotion returns a NumPy field).
        disp, info = repair_folds(motion.transpose(2, 1, 0, 3), max_iter=fold_repair)
        motion = _xp(disp).ascontiguousarray(disp.transpose(2, 1, 0, 3))
        if verbose:
            print(f"    fold repair: {info}", flush=True)

    corrected_mem = calFlow3d_Wei_v1.correctMotion(dat_mem, motion)  # (X, Y, Z)
    corrected_ca = calFlow3d_Wei_v1.correctMotion(dat_ca, motion)
    corrected_mov = calFlow3d_Wei_v1.correctMotion(dat_mov, motion)

    initial_error = float(np.mean((dat_mov - reference.dat_ref) ** 2))
    final_error = float(np.mean((corrected_mov - reference.dat_ref) ** 2))

    if verbose:
        reduction = 100.0 * (1.0 - final_error / initial_error) if initial_error > 0 else 0.0
        print(
            f"    error {initial_error:.2f} -> {final_error:.2f} ({reduction:+.1f}%)",
            flush=True,
        )

    # Back to (Z, Y, X)
    mem_out = corrected_mem.transpose(2, 1, 0)
    ca_out = corrected_ca.transpose(2, 1, 0)
    return ca_out, mem_out, initial_error, final_error


def _to_output_volume(
    ca_zyx: np.ndarray,
    mem_zyx: np.ndarray,
    *,
    ref_channel: int,
    sensor_channel: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Reassemble corrected channels into a (Z, C, Y, X) volume of ``dtype``."""
    nz, ny, nx = ca_zyx.shape
    out = np.zeros((nz, 2, ny, nx), dtype=np.float32)
    out[:, sensor_channel] = ca_zyx
    out[:, ref_channel] = mem_zyx

    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.clip(np.round(out), info.min, info.max)
    return out.astype(dtype)

def find_fixed_paths(dataset: Path) -> tuple[Path, Path]:
    """Locate the fixed reference volume and its mask in a dataset directory.

    Args:
        dataset (Path): dataset output directory.

    Returns:
        tuple[Path | None, Path | None]: (``fixed_NNNN.tif``, ``fixed_mask_NNNN.tif``).
    """
    # the fixed and fixed mask tif files are now stored in the dataset directory as
    # fixed_xxxx.tif and fixed_mask_xxxx.tif, where xxxx are digits from 0000 to 9999
    import re
    fixed_path = None
    fixed_mask_path = None
    for f in dataset.glob("fixed_*.tif"):
        if re.match(r"fixed_\d{4}\.tif", f.name):
            fixed_path = f
        elif re.match(r"fixed_mask_\d{4}\.tif", f.name):
            fixed_mask_path = f
    return fixed_path, fixed_mask_path

# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    """Fine-tune every selected volume of a dataset against the fixed reference.

    Reads ``<dataset>/<registered_subdir>/*.tif`` plus masks and writes fine-tuned volumes to
    ``<dataset>/<output_subdir>/`` (``registered_finetuned`` by default).

    Args:
        args (argparse.Namespace): options from :func:`build_parser`.

    Returns:
        int: exit code (0 = success, 2 = missing inputs / bad arguments).
    """
    dataset = Path(args.dataset)
    registered_dir = dataset / args.registered_subdir
    masks_dir = dataset / args.masks_subdir

    fixed_path, fixed_mask_path = find_fixed_paths(dataset)

    output_dir = dataset / args.output_subdir

    if not CUPY_AVAILABLE and not args.allow_cpu:
        print(
            "[ERROR] no usable GPU: CuPy is not installed or cannot reach a CUDA device. "
            "Run inside a GPU job after `uv sync` (see docs/gpu_setup.md), or pass --allow-cpu "
            "to run (~10x slower) on the CPU.",
            file=sys.stderr,
        )
        return 3
    print(f"[INFO] backend: {'GPU (CuPy)' if CUPY_AVAILABLE else 'CPU (NumPy) -- slow'}", flush=True)
    try:
        if not _resolve_preset(args):
            return 0
    except StaleBenchmark as exc:
        print(f"[ERROR] --preset auto: {exc}", file=sys.stderr)
        return 2
    warped_masks_dir = dataset / (args.warped_masks_subdir or f"{args.registered_subdir}_masks")
    if args.moving_mask == "warped" and not warped_masks_dir.is_dir():
        print(f"[WARN] --moving-mask warped: {warped_masks_dir} does not exist (re-run reg.py, which "
              "writes it); using the fixed mask instead.", flush=True)

    if not registered_dir.is_dir():
        print(f"[ERROR] registered directory not found: {registered_dir}", file=sys.stderr)
        return 2
    if fixed_path is None:
        print(f"[ERROR] no fixed_NNNN.tif reference in {dataset}", file=sys.stderr)
        return 2

    use_mask = not args.no_mask
    if use_mask and fixed_mask_path is None:
        print(
            f"[WARN] fixed mask not found ({fixed_mask_path}); "
            "reference registration will not be restricted to the worm.",
            flush=True,
        )

    # Optional GPU selection (only meaningful when CuPy/CUDA is available).
    if args.gpu is not None:
        try:
            from wholistic_registration.utils import cp

            if hasattr(cp, "cuda"):
                cp.cuda.Device(args.gpu).use()
                print(f"[INFO] Using GPU {args.gpu}", flush=True)
        except Exception as exc:  # pragma: no cover - depends on runtime env
            print(f"[WARN] Could not select GPU {args.gpu}: {exc}", flush=True)

    volumes = _list_volumes(registered_dir)
    if not volumes:
        print(f"[ERROR] no .tif volumes found in {registered_dir}", file=sys.stderr)
        return 2

    # Slice the work list: [start:end:stride], then cap with --limit.
    volumes = volumes[args.start : args.end : args.stride]
    if args.limit is not None:
        volumes = volumes[: args.limit]
    print(f"[INFO] {len(volumes)} volume(s) to process", flush=True)
    if args.auto_elastix is not None:
        try:
            _check_elastix_preset(volumes, args.auto_elastix)
        except StaleBenchmark as exc:
            print(f"[ERROR] --preset auto: {exc}", file=sys.stderr)
            return 2

    output_dir.mkdir(parents=True, exist_ok=True)

    # Peek the first moving volume to learn the target (Z, Y, X) shape and dtype.
    first_vol = _read_volume(volumes[0])
    n_channels = first_vol.shape[1]
    if max(args.ref_channel, args.sensor_channel) >= n_channels:
        print(
            f"[ERROR] channel index out of range: volume has {n_channels} channels",
            file=sys.stderr,
        )
        return 2
    target_zyx = (first_vol.shape[0], first_vol.shape[2], first_vol.shape[3])
    out_dtype = first_vol.dtype

    # Base option dictionary shared by every getMotion call.
    base_option = {
        "layer": args.layer,
        "iter": args.iter,
        "r": args.patch_radius,
        "zRatio": args.z_ratio,
        "movRange": args.mov_range,
        "tol": args.tolerance,
        "save_ite": max(args.iter, 1),  # disable periodic logging snapshots
        "smoothPenalty_raw": args.smooth_penalty,
    }

    fixed_vol = _read_volume(fixed_path)
    fixed_mask = _read_mask_2d(fixed_mask_path) if (use_mask and fixed_mask_path) else None

    mask_size_range = [args.mask_min_size, args.mask_max_size]
    reference = _build_reference(
        fixed_vol,
        fixed_mask,
        ref_channel=args.ref_channel,
        sensor_channel=args.sensor_channel,
        dual_channel=args.dual_channel,
        k=args.k,
        function=args.function,
        target_zyx=target_zyx,
        base_option=base_option,
        thres_factor=args.thres_factor,
        mask_size_range=mask_size_range,
        mask_outliers=args.mask_outliers,
    )
    print(
        f"[INFO] reference ready: dat_ref {reference.dat_ref.shape} (X,Y,Z), "
        f"smoothPenalty={reference.smooth_penalty:.4g}",
        flush=True,
    )

    option = dict(base_option)
    t0 = time.time()
    n_done = 0
    n_skipped = 0
    for i, vol_path in enumerate(volumes):
        out_path = output_dir / vol_path.name
        if out_path.exists() and not args.overwrite:
            n_skipped += 1
            continue

        moving_vol = first_vol if i == 0 else _read_volume(vol_path)

        moving_zyx = (moving_vol.shape[0], moving_vol.shape[2], moving_vol.shape[3])
        if moving_zyx != target_zyx:
            print(
                f"[WARN] {vol_path.name} shape {moving_zyx} differs from {target_zyx}; "
                "resizing reference to match this volume.",
                flush=True,
            )
            local_reference = _build_reference(
                fixed_vol,
                fixed_mask,
                ref_channel=args.ref_channel,
                sensor_channel=args.sensor_channel,
                dual_channel=args.dual_channel,
                k=args.k,
                function=args.function,
                target_zyx=moving_zyx,
                base_option=base_option,
                thres_factor=args.thres_factor,
                mask_size_range=mask_size_range,
                mask_outliers=args.mask_outliers,
            )
        else:
            local_reference = reference

        worm_mask = None
        if use_mask and args.moving_mask == "warped":
            # The moving mask carried through elastix's own transform (Z, Y, X), written by reg.py.
            wpath = warped_masks_dir / vol_path.name
            if wpath.is_file():
                worm_mask = _read_mask_3d(wpath)
                if worm_mask.shape != moving_zyx:
                    print(f"[WARN] {wpath} shape {worm_mask.shape} != {moving_zyx}; using the fixed mask", flush=True)
                    worm_mask = None
            elif warped_masks_dir.is_dir():
                print(f"[WARN] no {wpath}; using the fixed mask", flush=True)
            if worm_mask is None:
                worm_mask = fixed_mask
        elif use_mask and args.moving_mask == "fixed":
            # The moving volume is already in the fixed frame (elastix), so the fixed mask applies.
            worm_mask = fixed_mask
        elif use_mask:
            mask_path = masks_dir / vol_path.name
            if mask_path.is_file():
                worm_mask = _read_mask_2d(mask_path)
                if worm_mask.shape != (moving_zyx[1], moving_zyx[2]):
                    worm_mask = None
            if worm_mask is None and fixed_mask is not None:
                # Fall back to the fixed worm mask (volumes are already roughly aligned).
                worm_mask = fixed_mask

        print(f"[{i + 1}/{len(volumes)}] {vol_path.name}", flush=True)
        ca_out, mem_out, _e0, _e1 = _register_volume(
            moving_vol,
            worm_mask,
            local_reference,
            ref_channel=args.ref_channel,
            sensor_channel=args.sensor_channel,
            dual_channel=args.dual_channel,
            k=args.k,
            function=args.function,
            option=option,
            thres_factor=args.thres_factor,
            mask_size_range=mask_size_range,
            mask_outliers=args.mask_outliers,
            verbose=args.verbose,
            fold_repair=args.fold_repair,
        )

        out_vol = _to_output_volume(
            ca_out,
            mem_out,
            ref_channel=args.ref_channel,
            sensor_channel=args.sensor_channel,
            dtype=out_dtype,
        )
        tifffile.imwrite(
            str(out_path),
            out_vol,
            imagej=True,
            metadata={"axes": "ZCYX"},
        )
        n_done += 1

    elapsed = time.time() - t0
    print(
        f"[DONE] registered {n_done} volume(s), skipped {n_skipped} existing, "
        f"in {elapsed:.1f}s -> {output_dir}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``wholistic_g5ht.py``.

    Returns:
        argparse.ArgumentParser
    """
    p = argparse.ArgumentParser(
        description="Fine-tune already-registered g5ht volumes with WHOLISTIC registration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        required=True,
        help="Dataset directory containing registered/, fixed.tif, fixed_mask.tif and masks/.",
    )
    p.add_argument("--registered-subdir", default="registered_elastix", help="Sub-dir of moving volumes.")
    p.add_argument("--masks-subdir", default="masks", help="Sub-dir of per-volume worm masks.")
    p.add_argument(
        "--output-subdir",
        default="registered_finetuned",
        help="Output sub-dir for fine-tuned volumes.",
    )

    # Channels
    p.add_argument("--ref-channel", type=int, default=1, help="Structural channel index (red).")
    p.add_argument("--sensor-channel", type=int, default=0, help="Sensor channel index (green).")
    p.add_argument(
        "--dual-channel",
        action="store_true",
        help="Drive registration from membrane + weighted sensor instead of red only.",
    )
    p.add_argument("--k", type=float, default=0.0, help="Sensor weight for dual-channel mode.")
    p.add_argument(
        "--function",
        default="raw",
        choices=["raw", "sqrt", "log2", "log10"],
        help="Sensor channel transform for dual-channel mode.",
    )

    # Masking
    p.add_argument(
        "--no-mask",
        action="store_true",
        help="Do not restrict registration to the worm region.",
    )
    p.add_argument(
        "--mask-outliers",
        action="store_true",
        help="Also exclude bright intensity outliers (immune-cell style) inside the worm.",
    )
    p.add_argument("--thres-factor", type=float, default=5.0, help="z-score for outlier masking.")
    p.add_argument("--mask-min-size", type=int, default=5, help="Min outlier component size.")
    p.add_argument("--mask-max-size", type=int, default=4000, help="Max outlier component size.")

    # Preset + pyramid / optical-flow parameters. Options with default None take the --preset value.
    p.add_argument(
        "--preset",
        choices=list(PRESETS) + ["auto"],
        default="auto",
        help="Option preset (see module docstring); explicit flags below override it.",
    )
    p.add_argument("--layer", type=int, default=None, help="Number of pyramid layers [preset: 2].")
    p.add_argument(
        "-r", "--patch-radius", type=int, default=None, help="Patch radius (control pts) [preset: 5]."
    )
    p.add_argument("--iter", type=int, default=None, help="Max iterations per layer [preset: 10].")
    p.add_argument(
        "--smooth-penalty", type=float, default=None, help="Smoothness penalty weight [preset: 0.08]."
    )
    p.add_argument("--tolerance", type=float, default=1e-3, help="Convergence tolerance.")
    p.add_argument(
        "--mov-range", type=float, default=None, help="Max per-iteration motion update [preset: 5]."
    )
    p.add_argument(
        "--z-ratio",
        type=float,
        default=None,
        help=f"z / xy voxel size (dz/dx). g5ht voxels are {VOXEL_SIZE_XYZ_UM} um (x, y, z), so "
        f"the correct value is {Z_RATIO:g} [preset: {Z_RATIO:g}].",
    )

    # Work selection
    p.add_argument("--start", type=int, default=0, help="Start index into the volume list.")
    p.add_argument("--end", type=int, default=None, help="End index (exclusive) into the list.")
    p.add_argument("--stride", type=int, default=1, help="Process every Nth volume.")
    p.add_argument("--limit", type=int, default=None, help="Process at most this many volumes.")

    p.add_argument("--gpu", type=int, default=None, help="CUDA device id to use (if CuPy present).")
    p.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Run on the CPU (NumPy) if no GPU is usable instead of exiting with an error.",
    )
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p.add_argument("--verbose", action="store_true", help="Print per-volume error reduction.")
    p.add_argument(
        "--moving-mask",
        choices=["own", "fixed", "warped"],
        default=None,
        help="Moving-volume mask: 'own' = masks/<i>.tif (warped, pre-elastix frame; legacy), "
        "'fixed' = the fixed mask (correct frame for elastix-registered input) or 'warped' = "
        "the moving mask carried through elastix's transform (<registered-subdir>_masks/<i>.tif, "
        "written by reg.py) [preset: fixed; warped-mask: warped; legacy: own].",
    )
    p.add_argument(
        "--warped-masks-subdir",
        default=None,
        help="Sub-dir of the elastix-warped (Z,Y,X) masks for --moving-mask warped "
        "[default: <registered-subdir>_masks].",
    )
    p.add_argument(
        "--fold-repair",
        type=int,
        default=None,
        help="Max rounds of local motion-field smoothing where det(J) <= 0.05 (0 = off). "
        "40 removes folding while keeping most alignment [preset: 40; legacy: 0].",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point.

    Args:
        argv (list[str] | None): arguments (defaults to ``sys.argv[1:]``).

    Returns:
        int: exit code from :func:`run`.
    """
    args = build_parser().parse_args(argv)
    return run(args)



# ----------------------------------------------------------------------------
# Deformation regularity (fold detection / repair)
# ----------------------------------------------------------------------------
def jacobian_det(disp_zyx3):
    """det(I + grad u) of a (Z, Y, X, 3) voxel displacement field with components (ux, uy, uz).

    Values <= 0 mean the mapping folds (is not invertible) at that voxel. The sign does not depend
    on the voxel size, so voxel units are fine. Works on NumPy and CuPy arrays (result on the same
    device).
    """
    xp = _xp(disp_zyx3)
    g = [xp.gradient(disp_zyx3[..., k], axis=(2, 1, 0)) for k in range(3)]  # g[k][j] = du_k/dx_j
    a = [[g[k][j] + (1.0 if k == j else 0.0) for j in range(3)] for k in range(3)]
    det = (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )
    return det.astype(xp.float32)


def repair_folds(disp_zyx3: np.ndarray, max_iter: int = 20, thresh: float = 0.05, sigma: float = 1.5,
                 margin: int = 2) -> tuple[np.ndarray, dict]:
    """Remove folding from a (Z, Y, X, 3) displacement field by local smoothing.

    Each round finds voxels with det(J) <= ``thresh``, dilates that set by ``margin`` voxels and
    replaces the displacement there with its Gaussian-smoothed (``sigma`` voxels) version. Regions
    without folding are untouched, so alignment elsewhere is preserved.

    Runs on the GPU whenever CuPy is available (the GPU path uses ``cupyx.scipy.ndimage``), and
    returns the same array type it was given: a NumPy field (as ``getMotion`` returns) is copied to
    the GPU and back. On the CPU, 40 rounds on a g5ht volume take ~30-60 s instead of < 1 s.

    Returns:
        (repaired field, {"rounds", "fold_voxels_before", "fold_voxels_after"}).
    """
    if CUPY_AVAILABLE and _xp(disp_zyx3) is np:
        import cupy as cp

        d, info = repair_folds(cp.asarray(disp_zyx3), max_iter, thresh, sigma, margin)
        return cp.asnumpy(d), info
    xp = _xp(disp_zyx3)
    if xp is np:
        from scipy import ndimage as ndi
    else:
        from cupyx.scipy import ndimage as ndi

    d = disp_zyx3.astype(xp.float32, copy=True)
    before = int((jacobian_det(d) <= 0).sum())
    rounds = 0
    for rounds in range(1, max_iter + 1):
        bad = jacobian_det(d) <= thresh
        if not bool(bad.any()):
            rounds -= 1
            break
        # cupyx only implements iterations > 1 with brute_force=True (scipy accepts it too).
        region = ndi.binary_dilation(bad, iterations=margin, brute_force=True)
        for k in range(3):
            sm = ndi.gaussian_filter(d[..., k], sigma)
            d[..., k][region] = sm[region]
    return d, {"rounds": rounds, "fold_voxels_before": before,
               "fold_voxels_after": int((jacobian_det(d) <= 0).sum())}


if __name__ == "__main__":
    raise SystemExit(main())
