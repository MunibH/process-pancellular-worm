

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

Example
-------
    uv run python wholistic_g5ht.py \
        --dataset /orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001

Process only the first 10 volumes on GPU 0::

    uv run python wholistic_g5ht.py --dataset <DIR> --limit 10 --gpu 0
    uv run python wholistic_g5ht.py --dataset /orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001 --limit 10 --gpu 0
    uv run python wholistic_g5ht.py --dataset /orcd/data/flavell/001/g5ht/DATA/20260113/date-20260113_strain-ISg5HT-ADF-TeTx_condition-starvedpatch_worm005 --limit 10 --gpu 0

# run in jupyter notebook:

    !python wholistic_g5ht.py --dataset /orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001 --limit 10 --gpu 0
    # with smooth penalty set to 0.2
    !python wholistic_g5ht.py --dataset /orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001 --gpu 0 --smooth-penalty 0.2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

# The core algorithm primitives. ``wholistic_registration.utils`` transparently
# falls back to NumPy when CuPy/CUDA is unavailable, so this runs on CPU too.
from wholistic_registration.utils import calFlow3d_Wei_v1
from wholistic_registration.utils import mask as mask_mod
from wholistic_registration.utils import preprocess as prep
from wholistic_registration.utils.registration import transform as ca_transform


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
        worm_mask_yx: (Y, X) boolean worm mask (1 = worm) or None.
        nz: number of Z slices to broadcast across.
        dat_xyz: (X, Y, Z) image used for optional intensity-outlier masking.
        thres_factor: z-score threshold for the intensity-outlier mask.
        mask_size_range: connected-component size range for outlier filtering.
        mask_outliers: whether to also exclude bright intensity outliers.

    Returns:
        (X, Y, Z) boolean array; True = excluded from registration.
    """
    if worm_mask_yx is not None:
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

    if not registered_dir.is_dir():
        print(f"[ERROR] registered directory not found: {registered_dir}", file=sys.stderr)
        return 2
    if not fixed_path.is_file():
        print(f"[ERROR] fixed reference not found: {fixed_path}", file=sys.stderr)
        return 2

    use_mask = not args.no_mask
    if use_mask and not fixed_mask_path.is_file():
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
    fixed_mask = (
        _read_mask_2d(fixed_mask_path) if (use_mask and fixed_mask_path.is_file()) else None
    )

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
        if use_mask:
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

    # Pyramid / optical-flow parameters
    p.add_argument("--layer", type=int, default=2, help="Number of pyramid layers.")
    p.add_argument("-r", "--patch-radius", type=int, default=5, help="Patch radius (control pts).")
    p.add_argument("--iter", type=int, default=10, help="Max iterations per pyramid layer.")
    p.add_argument("--smooth-penalty", type=float, default=0.08, help="Smoothness penalty weight.")
    p.add_argument("--tolerance", type=float, default=1e-3, help="Convergence tolerance.")
    p.add_argument("--mov-range", type=float, default=5.0, help="Max per-iteration motion update.")
    p.add_argument(
        "--z-ratio",
        type=float,
        default=1.08 / 0.36,  # z spacing / xy spacing for the g5ht data; scales anisotropic z motion smoothness. dz=1.08 um per step, dx=dy=0.36um; zRatio = dz/dx
        help="z spacing / xy spacing; scales anisotropic z motion smoothness.",
    )

    # Work selection
    p.add_argument("--start", type=int, default=0, help="Start index into the volume list.")
    p.add_argument("--end", type=int, default=None, help="End index (exclusive) into the list.")
    p.add_argument("--stride", type=int, default=1, help="Process every Nth volume.")
    p.add_argument("--limit", type=int, default=None, help="Process at most this many volumes.")

    p.add_argument("--gpu", type=int, default=None, help="CUDA device id to use (if CuPy present).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p.add_argument("--verbose", action="store_true", help="Print per-volume error reduction.")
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


if __name__ == "__main__":
    raise SystemExit(main())
