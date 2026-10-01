from nd2reader import ND2Reader
import numpy as np
import itk
import sys
import os
import ast
import tifffile
import warnings; warnings.filterwarnings('ignore', category=UserWarning, module='itk')

from utils import get_noise_stack
import utils

from functools import partial

# # Force ITK and underlying OpenMP/MKL libraries to use 1 thread per process
# os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"

'''
Shear correction module for 3D image stacks using ITK elastix registration.
Processes ND2 files, applies noise correction, and performs shear correction
Trimmed z-slices can be specified.
'''

# noise_path = '/home/albert_w/scripts/noise_042925.tif'
# noise_tif = tifffile.imread(noise_path)
# noise_stack = np.stack([noise_tif] * 41, axis=0).astype(np.float32)


def _parse_bool(value):
    """Parse bool from Python bool or common string/int representations."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if v in {"0", "false", "f", "no", "n", "off"}:
            return False
    raise ValueError(f"Could not parse boolean value: {value!r}")


def _parse_z2keep(value, default=(2, -1)):
    """Parse z-slice keep tuple from tuple/list/string forms."""
    if value is None:
        return default

    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])

    if isinstance(value, str):
        s = value.strip()
        # Accept formats like "(2, -1)" or "2,-1".
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (tuple, list)) and len(parsed) == 2:
                return int(parsed[0]), int(parsed[1])
        except Exception:
            pass

        if "," in s:
            a, b = s.split(",", 1)
            return int(a.strip()), int(b.strip())

    raise ValueError(f"Could not parse z2keep value: {value!r}")


def _normalize_noise_stack(noise_stack, stack_shape):
    """Normalize noise stack to shape (Z, C, H, W) for stable subtraction.

    Accepted input shapes:
    - (H, W): one image, replicated to Z and C
    - (C, H, W): one z-plane with channels, replicated to Z
    - (Z, C, H, W): full stack (or Z=1, replicated)
    """
    z, c, h, w = stack_shape
    ns = np.asarray(noise_stack, dtype=np.float32)

    if ns.ndim == 2:
        ns = np.broadcast_to(ns[np.newaxis, np.newaxis, :, :], (z, c, h, w)).astype(np.float32)
        return ns

    if ns.ndim == 3:
        if ns.shape[0] != c:
            raise ValueError(
                f"Noise stack with shape {ns.shape} expected channels={c} in first dimension for 3D input"
            )
        if ns.shape[1:] != (h, w):
            raise ValueError(
                f"Noise stack spatial shape {ns.shape[1:]} does not match expected {(h, w)}"
            )
        ns = np.broadcast_to(ns[np.newaxis, :, :, :], (z, c, h, w)).astype(np.float32)
        return ns

    if ns.ndim == 4:
        if ns.shape[1] != c:
            raise ValueError(
                f"Noise stack channels mismatch: got {ns.shape[1]}, expected {c}"
            )
        if ns.shape[2:] != (h, w):
            raise ValueError(
                f"Noise stack spatial shape {ns.shape[2:]} does not match expected {(h, w)}"
            )

        if ns.shape[0] == z:
            return ns
        if ns.shape[0] == 1:
            ns = np.broadcast_to(ns, (z, c, h, w)).astype(np.float32)
            return ns

        # Fallback: average provided z noise profile and broadcast over z.
        ns_mean = np.mean(ns, axis=0, keepdims=True)
        ns = np.broadcast_to(ns_mean, (z, c, h, w)).astype(np.float32)
        return ns

    raise ValueError(f"Unsupported noise stack shape: {ns.shape}")


def _build_fallback_parameter_object():
    """Create a simpler rigid registration preset for difficult frames."""
    parameter_object = itk.ParameterObject.New()
    parameter_map = parameter_object.GetDefaultParameterMap('rigid', 2)
    parameter_map['AutomaticTransformInitialization'] = ['true']
    parameter_map['AutomaticTransformInitializationMethod'] = ['CenterOfGravity']
    parameter_map['MaximumNumberOfIterations'] = ['512']
    parameter_map['NumberOfSpatialSamples'] = ['2048']
    parameter_object.AddParameterMap(parameter_map)
    return parameter_object


def _save_registration_failure_debug(frame_dir, frame_index, slice_index, fixed, moving, error):
    """Persist images and summary stats for a failed registration attempt."""
    if frame_dir is None:
        return

    os.makedirs(frame_dir, exist_ok=True)

    fixed = np.asarray(fixed, dtype=np.float32)
    moving = np.asarray(moving, dtype=np.float32)

    with open(os.path.join(frame_dir, f"slice_{slice_index:02d}_error.txt"), "w") as f:
        f.write(f"frame_index={frame_index}\n")
        f.write(f"slice_index={slice_index}\n")
        f.write(f"error={type(error).__name__}: {error}\n")
        f.write(
            f"fixed_shape={fixed.shape}, min={float(fixed.min())}, max={float(fixed.max())}, "
            f"mean={float(fixed.mean())}, std={float(fixed.std())}\n"
        )
        f.write(
            f"moving_shape={moving.shape}, min={float(moving.min())}, max={float(moving.max())}, "
            f"mean={float(moving.mean())}, std={float(moving.std())}\n"
        )

    tifffile.imwrite(os.path.join(frame_dir, f"slice_{slice_index:02d}_fixed.tif"), fixed, imagej=True)
    tifffile.imwrite(os.path.join(frame_dir, f"slice_{slice_index:02d}_moving.tif"), moving, imagej=True)

def get_stack(input_nd2, index, noise_stack, stack_shape=(41, 2, 512, 512), zplane_to_keep=(2,-1)):
    """Extracts and preprocesses a specific stack from the ND2 file, returns float32 array with trimmed z-slices."""

    noise_stack = _normalize_noise_stack(noise_stack, stack_shape)

    stack = np.zeros(stack_shape, np.float32)
    frame_indices = np.arange(stack_shape[0] * index, stack_shape[0] * (index + 1))
    with ND2Reader(input_nd2) as f:
        for i, j in enumerate(frame_indices):
            stack[i, 0] = f.get_frame_2D(0, j)
            stack[i, 1] = f.get_frame_2D(1, j)
    denoised = np.clip(stack - noise_stack, 0, 4095)

    if stack_shape[0]==1:
        return denoised
    else:
        start, end = zplane_to_keep

        if end == -1:
            return denoised[start:]
        else:
            return denoised[start:end]

def register(fixed, moving, parameter_object, threads=8, log_dir=None, log_name=None):
    """Performs rigid registration between two images using ITK's elastix.

    If both ``log_dir`` and ``log_name`` are provided, elastix writes its log to
    ``log_dir/log_name`` (useful for inspecting registration failures).
    """
    fixed_img = itk.image_from_array(np.ascontiguousarray(fixed))
    moving_img = itk.image_from_array(np.ascontiguousarray(moving))

    if log_dir is not None and log_name is not None:
        os.makedirs(log_dir, exist_ok=True)
        return itk.elastix_registration_method(
            fixed_img,
            moving_img,
            parameter_object=parameter_object,
            number_of_threads=threads,
            log_to_console=False,
            log_to_file=True,
            log_file_name=log_name,
            output_directory=log_dir,
        )

    return itk.elastix_registration_method(
        fixed_img,
        moving_img,
        parameter_object=parameter_object,
        number_of_threads=threads,
        log_to_console=False,
    )

def shear_correct(stack, parameter_object, log_dir=None, frame_index=None):
    """Performs shear correction using RFP channel as reference, propagating from max intensity slice.

    Registration is attempted first with ``parameter_object`` and then with a simpler
    fallback preset. If both fail, the original slice is kept and diagnostic artifacts
    (elastix log, fixed/moving images, summary stats) are written under ``log_dir``.
    """
    rfp_means = np.mean(stack[:, 1], axis=(1, 2))
    max_rfp_z = int(np.argmax(rfp_means))
    output = stack.copy()

    frame_dir = None
    if log_dir is not None and frame_index is not None:
        frame_dir = os.path.join(log_dir, f"frame_{frame_index:04d}")

    def _register_pair(rfp_fixed, rfp_moving, slice_index, direction_label):
        """Try the primary registration, then a simpler fallback before giving up."""
        try:
            return register(rfp_fixed, rfp_moving, parameter_object)
        except Exception:
            # Retry with a simpler preset, capturing the elastix log for inspection.
            log_name = f"slice_{slice_index:02d}.log" if frame_dir is not None else None
            try:
                return register(
                    rfp_fixed,
                    rfp_moving,
                    _build_fallback_parameter_object(),
                    log_dir=frame_dir,
                    log_name=log_name,
                )
            except Exception as fallback_error:
                _save_registration_failure_debug(
                    frame_dir, frame_index, slice_index, rfp_fixed, rfp_moving, fallback_error
                )
                print(
                    f"Frame {frame_index} {direction_label} slice {slice_index}: "
                    f"registration failed, keeping original slice."
                )
                return None, None

    # Propagate from the brightest RFP slice outward in both directions.
    for i in range(max_rfp_z - 1, -1, -1):
        rfp_reg, params = _register_pair(output[i+1, 1], output[i, 1], i, 'upward')
        if params is None:
            continue
        gfp_reg = itk.transformix_filter(itk.image_from_array(np.ascontiguousarray(output[i, 0])), params)
        output[i, 0] = np.asarray(gfp_reg)
        output[i, 1] = np.asarray(rfp_reg)

    for i in range(max_rfp_z + 1, len(output)):
        rfp_reg, params = _register_pair(output[i-1, 1], output[i, 1], i, 'downward')
        if params is None:
            continue
        gfp_reg = itk.transformix_filter(itk.image_from_array(np.ascontiguousarray(output[i, 0])), params)
        output[i, 0] = np.asarray(gfp_reg)
        output[i, 1] = np.asarray(rfp_reg)
    return output

def process_one(index, input_nd2, noise_stack, out_dir, stack_shape=(41, 2, 512, 512), zplane_to_keep=(2,-1), skip_shear_correction=False, force=False):
    """shear correct a single frame index"""
    try:
        tif_path = os.path.join(out_dir, f"{index:04d}.tif")

        # --- shear correction ---
        if not force and os.path.exists(tif_path):
            return
        shear_correct_parameter_object = itk.ParameterObject.New()
        shear_correct_parameter_map = shear_correct_parameter_object.GetDefaultParameterMap('rigid', 4)
        shear_correct_parameter_object.AddParameterMap(shear_correct_parameter_map)
        
        # # add bspline to parameter object for smoother transformations
        # shear_correct_parameter_map_bspline = shear_correct_parameter_object.GetDefaultParameterMap('bspline', 4)
        # shear_correct_parameter_map_bspline['FinalGridSpacingInVoxels'] = ['16']
        # shear_correct_parameter_object.AddParameterMap(shear_correct_parameter_map_bspline)

        stack = get_stack(input_nd2, index, noise_stack, stack_shape, zplane_to_keep)
        if skip_shear_correction:
            shear_corrected = stack
        else:
            # Place elastix failure logs one directory up from the output dir.
            log_dir = os.path.join(os.path.dirname(out_dir), 'elx_log_shear_correct')
            shear_corrected = shear_correct(stack, shear_correct_parameter_object, log_dir=log_dir, frame_index=index)

        shear_corrected = np.clip(shear_corrected, 0, 4095).astype(np.uint16)
        # Atomic write: write to a temp file then rename, so a worker killed
        # mid-write never leaves a partial .tif that skip-existing trusts.
        tmp_path = tif_path + ".tmp"
        tifffile.imwrite(tmp_path, shear_corrected, imagej=True)
        os.replace(tmp_path, tif_path)
    except Exception as e:
        # Re-raise as RuntimeError so it can be pickled back to the parent process
        raise RuntimeError(f"Frame {index}: {type(e).__name__}: {e}") from None


def main():
    """
    Main pipeline: process multiple frame indices in parallel.
    Usage:
        python preprocess.py <input_nd2> <start_index> <end_index> <noise_path> [n_workers]
    """
    input_nd2 = sys.argv[1]
    start_idx = int(sys.argv[2])
    end_idx = int(sys.argv[3])
    noise_pth = sys.argv[4]
    stack_length = int(sys.argv[5])
    n_workers = int(sys.argv[6]) if sys.argv[6].lower() != 'all' else 10
    num_frames, height, width, num_channels = int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10])
    stack_shape = (stack_length,num_channels,height,width)
    z2keep = _parse_z2keep(sys.argv[11], default=(2, -1)) if len(sys.argv) > 11 else (2, -1)
    skip_shear_correction = _parse_bool(sys.argv[12]) if len(sys.argv) > 12 else False
    force = _parse_bool(sys.argv[13]) if len(sys.argv) > 13 else False

    if skip_shear_correction:
        out_dir = os.path.join(os.path.splitext(input_nd2)[0], 'not_shear_corrected')
    else:
        out_dir = os.path.join(os.path.splitext(input_nd2)[0], 'shear_corrected')
    # out_dir = os.path.join(os.path.splitext(input_nd2)[0], 'not_trimmed')
    os.makedirs(out_dir, exist_ok=True)

    noise_stack = get_noise_stack(noise_pth, stack_length=stack_length)

    # --- prepare parallel job list ---
    all_indices = list(range(start_idx, end_idx + 1))
    if force:
        indices = all_indices
    else:
        indices = [i for i in all_indices if not os.path.exists(os.path.join(out_dir, f"{i:04d}.tif"))]
    n_skipped = len(all_indices) - len(indices)
    if n_skipped:
        print(f"Skipping {n_skipped} already shear-corrected frame(s); processing {len(indices)} remaining.")
    if not indices:
        print("Nothing to do for shear_correct (all frames already exist).")
        return
    print(f"Processing {len(indices)} stacks ({start_idx}-{end_idx}) using {n_workers} workers...", flush=True)

    utils.run_parallel_frames(
        indices,
        partial(process_one, input_nd2=input_nd2, noise_stack=noise_stack, out_dir=out_dir,
                stack_shape=stack_shape, zplane_to_keep=z2keep,
                skip_shear_correction=skip_shear_correction, force=force),
        n_workers=n_workers,
        desc='shear_correct',
    )

    print("Parallel preprocessing complete.", flush=True)


if __name__ == "__main__":
    main()
