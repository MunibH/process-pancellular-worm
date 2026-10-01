from nd2reader import ND2Reader
import numpy as np
import itk
import sys
import os
import tifffile
import warnings; warnings.filterwarnings('ignore', category=UserWarning, module='itk')

import utils

from multiprocessing import cpu_count
from functools import partial

# Force ITK and underlying OpenMP/MKL libraries to use 1 thread per process
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# noise_path = '/home/albert_w/scripts/noise_042925.tif'
# noise_tif = tifffile.imread(noise_path)
# noise_stack = np.stack([noise_tif] * 41, axis=0).astype(np.float32)

def get_stack(input_nd2, index, noise_stack, stack_shape=(41, 2, 512, 512), zplane_to_keep=(2,-1)):
    """Extracts and preprocesses a specific stack from the ND2 file, returns float32 array with trimmed z-slices."""

    if stack_shape[0]==1:
        noise_stack = np.mean(noise_stack,axis=0)
        noise_stack = noise_stack[np.newaxis,:,:,:]
    elif stack_shape[0] != 41:
        noise_stack = np.mean(noise_stack,axis=0)
        noise_stack = noise_stack[np.newaxis,:,:,:]

    stack = np.zeros(stack_shape, np.float32)
    frame_indices = np.arange(stack_shape[0] * index, stack_shape[0] * (index + 1))
    with ND2Reader(input_nd2) as f:
        for i, j in enumerate(frame_indices):
            stack[i] = f.get_frame_2D(0, j), f.get_frame_2D(1, j)
    denoised = np.clip(stack - noise_stack, 0, 4095)

    if stack_shape[0]==1:
        return denoised
    else:
        start, end = zplane_to_keep

        if end == -1:
            return denoised[start:]
        else:
            return denoised[start:end+1]
    

def get_3d_rigid_parameter_object(num_resolutions=3):
    """Creates an optimized parameter object for 3D rigid registration.
    
    Uses EulerTransform which provides 6 degrees of freedom:
    - 3 rotation angles (Rx, Ry, Rz)
    - 3 translation components (Tx, Ty, Tz)
    
    Args:
        num_resolutions: Number of multi-resolution pyramid levels (default: 3)
    
    Returns:
        ITK ParameterObject configured for 3D rigid registration
    """
    parameter_object = itk.ParameterObject.New()
    parameter_map = parameter_object.GetDefaultParameterMap('rigid', num_resolutions)

    parameter_map['WriteResultImage'] = ['false']
    
    # Explicitly set EulerTransform for proper 3D rigid registration
    parameter_map['Transform'] = ['EulerTransform']
    
    # Enable automatic scales estimation for better rotation/translation balance
    parameter_map['AutomaticScalesEstimation'] = ['true']
    
    # Center of rotation initialization at image center
    # parameter_map['AutomaticTransformInitialization'] = ['true']
    # parameter_map['AutomaticTransformInitializationMethod'] = ['CenterOfGravity']
    
    # Optimizer settings for robust convergence
    parameter_map['MaximumNumberOfIterations'] = ['1024']
    parameter_map['NumberOfSpatialSamples'] = ['4096']
    
    # Use mutual information metric (good for multi-channel alignment)
    parameter_map['Metric'] = ['AdvancedMattesMutualInformation']
    
    # Interpolation
    parameter_map['Interpolator'] = ['BSplineInterpolator']
    parameter_map['ResampleInterpolator'] = ['FinalBSplineInterpolator']
    parameter_map['FinalBSplineInterpolationOrder'] = ['3']
    
    parameter_object.AddParameterMap(parameter_map)
    return parameter_object


def register(fixed, moving, parameter_object, threads=8, log_dir=None, index=None):
    """Performs rigid registration between two images using ITK's elastix."""
    
    # Always enable console logging AND file logging if specified
    if log_dir is not None and index is not None:
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"elastix_log_{index:04d}.txt")
        return itk.elastix_registration_method(
            fixed, moving,
            parameter_object=parameter_object, 
            number_of_threads=threads,
            log_to_console=False,
            log_to_file=True, 
            log_file_name=log_file,
            output_directory=log_dir
        )
    else:
        return itk.elastix_registration_method(
            fixed, moving,
            parameter_object=parameter_object, 
            number_of_threads=threads,
            log_to_console=False
        )


def align_channels(stack, parameter_object):
    """Aligns GFP to RFP channel using max intensity slices."""

    gfp_moving, rfp_fixed = np.max(stack, axis=0)
    _, params = register(rfp_fixed, gfp_moving, parameter_object)


    # for i in range(stack.shape[0]):
    #     stack[i,0,:,:] = itk.transformix_filter(stack[i,0,:,:], params)
    # channel_aligned = stack.copy()

    return params

def align_channels_3d(stack, parameter_object, log_dir=None, index=None):
    """Aligns GFP to RFP channel using the entire 3D volume.
    
    Args:
        stack: 4D array of shape (Z, C, H, W) where C=2 (GFP, RFP)
        parameter_object: ITK elastix parameter object for registration
        log_dir: Directory to save log files
        index: Frame index for log filename
    
    Returns:
        params: Registration transform parameters
    """
    # Extract 3D volumes for each channel: (Z, H, W)
    gfp_moving = stack[:, 0, :, :].astype(np.float32)
    rfp_fixed = stack[:, 1, :, :].astype(np.float32)
    
    # # Validate images before registration
    # print(f"Frame {index}: GFP shape={gfp_moving.shape}, range=[{gfp_moving.min():.1f}, {gfp_moving.max():.1f}]")
    # print(f"Frame {index}: RFP shape={rfp_fixed.shape}, range=[{rfp_fixed.min():.1f}, {rfp_fixed.max():.1f}]")
    
    # Check for issues
    if np.all(gfp_moving == 0) or np.all(rfp_fixed == 0):
        raise ValueError(f"Frame {index}: One of the channels is all zeros!")
    if gfp_moving.shape != rfp_fixed.shape:
        raise ValueError(f"Frame {index}: Shape mismatch - GFP: {gfp_moving.shape}, RFP: {rfp_fixed.shape}")
    
    # Convert to ITK images for 3D registration
    rfp_fixed_itk = itk.image_view_from_array(rfp_fixed)
    gfp_moving_itk = itk.image_view_from_array(gfp_moving)
    
    _, params = register(rfp_fixed_itk, gfp_moving_itk, parameter_object, 
                        log_dir=log_dir, index=index)

    return params

def process_one(index, input_nd2, noise_stack, out_dir, stack_shape=(41, 2, 512, 512), align_with_beads=False, zplane_to_keep=(2,-1), force=False):
    """Process a single frame index (shear correction + channel alignment)."""
    # Skip if this frame's transform was already written on a previous run.
    # Lets the job recover from kills/hangs by just re-submitting it.
    txt_fn = os.path.join(out_dir, "txt", f"{index:04d}.txt")
    if os.path.exists(txt_fn) and not force:
        return
    try:
        # Use optimized 3D rigid registration parameters
        channel_align_parameter_object = get_3d_rigid_parameter_object(num_resolutions=3)

        # Create log directory
        log_dir = os.path.join(out_dir, "elastix_logs")
        os.makedirs(log_dir, exist_ok=True)

        if align_with_beads:
            beads_nd2 = input_nd2
            beads_pth = out_dir

            os.makedirs(beads_pth, exist_ok=True)
            txt_pth = os.path.join(beads_pth, "txt")
            os.makedirs(txt_pth, exist_ok=True)

            # beads don't need to be shear corrected, just load the denoised stack
            stack = get_stack(beads_nd2, index, noise_stack, stack_shape=stack_shape, zplane_to_keep=zplane_to_keep)
            stack = np.clip(stack, 0, 4095).astype(np.float32)

            params = align_channels_3d(stack, channel_align_parameter_object, 
                                    log_dir=log_dir, index=index)
            # Atomic write: write to a temp file then rename, so a worker killed
            # mid-write never leaves a partial .txt that skip-existing trusts.
            tmp_fn = txt_fn + ".tmp"
            params.WriteParameterFile(params, tmp_fn)
            os.replace(tmp_fn, txt_fn)

        else:
            shear_correct_pth = os.path.join(out_dir, "shear_corrected")
            shear_correct_fn = os.path.join(shear_correct_pth, f"{index:04d}.tif")

            txt_pth = os.path.join(out_dir, "txt")
            os.makedirs(txt_pth, exist_ok=True)

            shear_corrected = tifffile.imread(shear_correct_fn).astype(np.float32)

            params = align_channels_3d(shear_corrected, channel_align_parameter_object,
                                    log_dir=log_dir, index=index)
            tmp_fn = txt_fn + ".tmp"
            params.WriteParameterFile(params, tmp_fn)
            os.replace(tmp_fn, txt_fn)

    except Exception as e:
        # Re-raise as RuntimeError so it can be pickled back to the parent process
        # raise RuntimeError(f"Frame {index}: {type(e).__name__}: {e}") from None
        # # Optionally, write an empty parameter file to indicate failure
        # with open(txt_fn, 'w') as f:
        #     f.write("# Registration failed\n")
        #     f.write(f"# Error: {e}\n")
        # # do nothing
        print(f"Frame {index}: {type(e).__name__}: {e}")

def main():
    """
    Main pipeline: process multiple frame indices in parallel.
    Usage:
        python preprocess.py <input_nd2> <start_index> <end_index> <noise_path> [n_workers]
    """
    # sys.argv positions (keep in sync with batch_pipeline_stage1.py / pipeline.ipynb):
    #   [1]=input_nd2 [2]=start [3]=end [4]=noise [5]=stack_length [6]=n_workers
    #   [7]=num_frames [8]=height [9]=width [10]=num_channels
    #   [11]=every_other [12]=align_with_beads [13]=force
    input_nd2 = sys.argv[1]
    start_idx = int(sys.argv[2])
    end_idx = int(sys.argv[3])
    noise_pth = sys.argv[4]
    stack_length = int(sys.argv[5])
    n_workers = int(sys.argv[6]) if len(sys.argv) > 6 else cpu_count()
    num_frames, height, width, num_channels = int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10])
    stack_shape = (stack_length,num_channels,height,width)
    every_other = int(sys.argv[11]) if len(sys.argv) > 11 else False
    align_with_beads = int(sys.argv[12]) if len(sys.argv) > 12 else False
    force = int(sys.argv[13]) if len(sys.argv) > 13 else False

    out_dir = os.path.splitext(input_nd2)[0]

    noise_stack = utils.get_noise_stack(noise_pth)

    # --- prepare parallel job list ---
    if every_other:
        indices = list(range(start_idx, end_idx + 1, 2))
    else:
        indices = list(range(start_idx, end_idx + 1))
    print(f"Processing {len(indices)} stacks ({start_idx}-{end_idx}) using {n_workers} workers...", flush=True)

    utils.run_parallel_frames(
        indices,
        partial(process_one, input_nd2=input_nd2, noise_stack=noise_stack, out_dir=out_dir,
                stack_shape=stack_shape, align_with_beads=align_with_beads, force=force),
        n_workers=n_workers,
        desc='channel_align',
    )

    print("Parallel preprocessing complete.", flush=True)

    # Report how many per-frame transforms were actually produced. Failed
    # registrations write no .txt (see process_one) and would otherwise silently
    # shrink the sample that the median alignment is computed from.
    txt_dir = os.path.join(out_dir, "txt")
    produced = len([n for n in os.listdir(txt_dir) if n.endswith(".txt")]) if os.path.isdir(txt_dir) else 0
    expected = len(indices)
    if produced < expected:
        print(f"WARNING: channel alignment produced {produced}/{expected} transforms "
              f"({expected - produced} frame(s) failed).", flush=True)
    else:
        print(f"channel alignment: {produced}/{expected} transforms written.", flush=True)


if __name__ == "__main__":
    main()
