"""reg.py
Summary:
    - register: Registers moving stack to fixed stack using RFP channel and applies transform to GFP channel.
    - register_munib: Similar to register but with custom parameter settings for rigid and affine registration.
Registration details:
    The registration is performed using the RFP channel of the moving and fixed stacks.
    The transform obtained from registering the RFP channel is then applied to the GFP channel of the moving stack.
    The registration uses rigid, affine, and bspline transformations in sequence to align the moving stack to the fixed stack.
    rigid transformation aligns the moving stack to the fixed stack based on rotation and translation.
    affine transformation further refines the alignment by allowing scaling and shearing.
    bspline transformation allows for non-rigid, local deformations to achieve precise alignment.
"""

import tifffile
import numpy as np
import scipy.ndimage as ndi
import itk
import sys
import os
import glob
import json
import time


#get channels out of stacks
def register(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack):
	"""Elastix-register a moving volume to the fixed volume (rigid, affine, 3x B-spline).

	Legacy: images carry unit spacing (voxels), not the physical voxel size. ``main()`` no longer
	calls this; the same recipe is the ``baseline_unit`` preset, and ``baseline`` runs it at
	0.36 x 0.36 x 1.08 um (``registration/elastix_presets.py``).

	The transform is estimated on the RFP channel, restricted to the masks, then applied
	to GFP with transformix.

	Args:
	    fixed_stack (np.ndarray): (Z, 2, H, W) fixed volume (channel 0 = GFP, 1 = RFP).
	    fixed_mask_stack (np.ndarray): (Z, H, W) fixed mask.
	    moving_stack (np.ndarray): (Z, 2, H, W) moving (warped) volume.
	    moving_mask_stack (np.ndarray): (Z, H, W) moving mask.

	Returns:
	    tuple: ((Z, 2, 200, 500) uint16 registered volume clipped to [0, 4095],
	    elastix transform ParameterObject).
	"""
	fixed_rfp = fixed_stack[:, 1].copy().astype(np.float32)
	moving_gfp, moving_rfp = moving_stack[:, 0].copy().astype(np.float32), moving_stack[:, 1].copy().astype(np.float32)

	fixed_image = itk.image_from_array(fixed_rfp)
	moving_image = itk.image_from_array(moving_rfp)

	#initialize registration parameters
	parameter_object = itk.ParameterObject.New()
	default_rigid_parameter_map = parameter_object.GetDefaultParameterMap('rigid', 4)
	parameter_object.AddParameterMap(default_rigid_parameter_map)
	default_affine_parameter_map = parameter_object.GetDefaultParameterMap('affine', 4)
	parameter_object.AddParameterMap(default_affine_parameter_map)
	default_bspline_128_parameter_map = parameter_object.GetDefaultParameterMap('bspline', 4, 128)
	parameter_object.AddParameterMap(default_bspline_128_parameter_map)
	default_bspline_64_parameter_map = parameter_object.GetDefaultParameterMap('bspline', 4, 64)
	parameter_object.AddParameterMap(default_bspline_64_parameter_map)
	default_bspline_32_parameter_map = parameter_object.GetDefaultParameterMap('bspline', 4, 32)
	parameter_object.AddParameterMap(default_bspline_32_parameter_map)

	fixed_mask = itk.image_from_array(fixed_mask_stack.astype(np.uint8))
	moving_mask = itk.image_from_array(moving_mask_stack.astype(np.uint8))

	#register rfp first and then apply transform to gfp
	registered_rfp, transform_parameters = itk.elastix_registration_method(fixed_image, moving_image, parameter_object,
																		   fixed_mask=fixed_mask, moving_mask=moving_mask)
	moving_gfp_image = itk.image_from_array(moving_gfp)
	registered_gfp = itk.transformix_filter(moving_gfp_image, transform_parameters)

	#initialize and fill output
	registered_rfp_np = itk.GetArrayFromImage(registered_rfp)
	registered_gfp_np = itk.GetArrayFromImage(registered_gfp)
	output_stack = np.zeros((fixed_stack.shape[0], 2, 200, 500), np.uint16)
	output_stack[:, 0] = np.clip(registered_gfp_np, 0, 4095).astype(np.uint16)
	output_stack[:, 1] = np.clip(registered_rfp_np, 0, 4095).astype(np.uint16)
 
	# return output stack and transform parameters for potential debugging/analysis
	# output stack dtype: uint16, shape: (Z, 2, 200, 500)
	return output_stack, transform_parameters

def register_munib(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack):
	"""Variant of :func:`register` with tuned elastix iteration/resolution/sampling settings.

	Same inputs and outputs as :func:`register`. Not used by :func:`main`.
	"""
	 
	fixed_rfp = fixed_stack[:, 1].copy()
	moving_gfp, moving_rfp = moving_stack[:, 0].copy(), moving_stack[:, 1].copy()
	fixed_mask_stack = itk.image_view_from_array(fixed_mask_stack.astype(np.ubyte))
	moving_mask_stack = itk.image_view_from_array(moving_mask_stack.astype(np.ubyte))
	 
	#initialize registration parameters
	parameter_object = itk.ParameterObject.New()
	 # Rigid
	rigid_map = parameter_object.GetDefaultParameterMap('rigid', 4)
	rigid_map['MaximumNumberOfIterations'] = ['512']
	rigid_map['NumberOfResolutions'] = ['4']
	rigid_map['NumberOfSpatialSamples'] = ['4096']
	parameter_object.AddParameterMap(rigid_map)
	
	# Affine
	affine_map = parameter_object.GetDefaultParameterMap('affine', 4)
	affine_map['MaximumNumberOfIterations'] = ['512']
	affine_map['NumberOfResolutions'] = ['3']
	affine_map['NumberOfSpatialSamples'] = ['4096']
	parameter_object.AddParameterMap(affine_map)
	
	# # Multi-resolution B-splines
	# for grid_spacing in [64, 32, 16]:
	# 	bspline_map = parameter_object.GetDefaultParameterMap('bspline', 3, grid_spacing)
	# 	bspline_map['MaximumNumberOfIterations'] = ['512']
	# 	bspline_map['NumberOfResolutions'] = ['3']
	# 	bspline_map['NumberOfSpatialSamples'] = ['4096']
		
	# 	# Add regularization
	# 	bspline_map['Metric'] = ['AdvancedMattesMutualInformation', 'TransformBendingEnergyPenalty']
	# 	bspline_map['Metric0Weight'] = ['1.0']
	# 	bspline_map['Metric1Weight'] = ['1.0']
		
	# 	parameter_object.AddParameterMap(bspline_map)
	 
	#register rfp first and then apply transform to gfp
	registered_rfp, transform_parameters = itk.elastix_registration_method(fixed_rfp, moving_rfp, parameter_object,
																		   fixed_mask=fixed_mask_stack, moving_mask=moving_mask_stack)
	registered_gfp = itk.transformix_filter(moving_gfp, transform_parameters)
	 
	#initialize and fill output
	output_stack = np.zeros((117, 2, 200, 500), np.uint16)
	output_stack[:, 0] = np.clip(registered_gfp, 0, 4095)
	output_stack[:, 1] = np.clip(registered_rfp, 0, 4095)

	return output_stack, transform_parameters


def register_simple(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack):
	"""
	Simplest registration with explicit ITK image creation.
	Use this first to debug.
	"""
	# Extract channels and convert to float32
	fixed_rfp = fixed_stack[:, 1].copy().astype(np.float32)
	moving_gfp = moving_stack[:, 0].copy().astype(np.float32)
	moving_rfp = moving_stack[:, 1].copy().astype(np.float32)
	
	print(f"Data shapes: fixed_rfp={fixed_rfp.shape}, moving_rfp={moving_rfp.shape}")
	print(f"Data types: fixed_rfp={fixed_rfp.dtype}, moving_rfp={moving_rfp.dtype}")
	print(f"Data ranges: fixed=[{fixed_rfp.min():.1f}, {fixed_rfp.max():.1f}], moving=[{moving_rfp.min():.1f}, {moving_rfp.max():.1f}]")
	
	# Create ITK images directly from arrays with correct type
	fixed_image = itk.image_from_array(fixed_rfp)
	moving_image = itk.image_from_array(moving_rfp)
	
	# Create masks
	fixed_mask = itk.image_from_array(fixed_mask_stack.astype(np.uint8))
	moving_mask = itk.image_from_array(moving_mask_stack.astype(np.uint8))
	
	# Setup parameters
	parameter_object = itk.ParameterObject.New()
	
	default_rigid = parameter_object.GetDefaultParameterMap('rigid', 3)  # Changed to 3D
	parameter_object.AddParameterMap(default_rigid)
	
	default_affine = parameter_object.GetDefaultParameterMap('affine', 3)
	parameter_object.AddParameterMap(default_affine)
	
	default_bspline = parameter_object.GetDefaultParameterMap('bspline', 3, 32)
	parameter_object.AddParameterMap(default_bspline)
	
	print("Starting registration...")
	
	try:
		registered_rfp, transform_params = itk.elastix_registration_method(
			fixed_image, 
			moving_image, 
			parameter_object,
			fixed_mask=fixed_mask, 
			moving_mask=moving_mask,
			log_to_console=True
		)
	except RuntimeError as e:
		print(f"\nRegistration failed with error: {e}")
		raise e
	
	print("Applying transform to GFP...")
	moving_gfp_image = itk.GetImageFromArray(moving_gfp)
	moving_gfp_image = moving_gfp_image.astype(np.uint16)
	registered_gfp = itk.transformix_filter(moving_gfp_image, transform_params)
	
	# Convert back to numpy
	registered_rfp_np = itk.GetArrayFromImage(registered_rfp)
	registered_gfp_np = itk.GetArrayFromImage(registered_gfp)
	
	# Prepare output
	z_size = registered_rfp_np.shape[0]
	output_stack = np.zeros((z_size, 2, 200, 500), dtype=np.uint16)
	output_stack[:, 0] = np.clip(registered_gfp_np, 0, 4095).astype(np.uint16)
	output_stack[:, 1] = np.clip(registered_rfp_np, 0, 4095).astype(np.uint16)
	
	print('Done')
	
	return output_stack, transform_params


def register_fast(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack):
	"""
	Faster registration: rigid + affine + single B-spline.
	"""
	fixed_rfp = fixed_stack[:, 1].copy().astype(np.float32)
	moving_gfp = moving_stack[:, 0].copy().astype(np.float32)
	moving_rfp = moving_stack[:, 1].copy().astype(np.float32)
	
	ImageType = itk.Image[itk.F, 3]
	MaskType = itk.Image[itk.UC, 3]
	
	fixed_image = itk.GetImageFromArray(fixed_rfp).astype(ImageType)
	moving_image = itk.GetImageFromArray(moving_rfp).astype(ImageType)
	fixed_mask = itk.GetImageFromArray(fixed_mask_stack.astype(np.uint8)).astype(MaskType)
	moving_mask = itk.GetImageFromArray(moving_mask_stack.astype(np.uint8)).astype(MaskType)
	
	parameter_object = itk.ParameterObject.New()
	
	rigid_map = parameter_object.GetDefaultParameterMap('rigid', 3)
	rigid_map['MaximumNumberOfIterations'] = ['256']
	parameter_object.AddParameterMap(rigid_map)
	
	affine_map = parameter_object.GetDefaultParameterMap('affine', 3)
	affine_map['MaximumNumberOfIterations'] = ['256']
	parameter_object.AddParameterMap(affine_map)
	
	bspline_map = parameter_object.GetDefaultParameterMap('bspline', 3, 32)
	bspline_map['MaximumNumberOfIterations'] = ['256']
	parameter_object.AddParameterMap(bspline_map)
	
	registered_rfp, transform_params = itk.elastix_registration_method(
		fixed_image, moving_image, parameter_object,
		fixed_mask=fixed_mask, moving_mask=moving_mask,
		log_to_console=False
	)
	
	moving_gfp_image = itk.GetImageFromArray(moving_gfp).astype(ImageType)
	registered_gfp = itk.transformix_filter(moving_gfp_image, transform_params)
	
	registered_rfp_np = itk.GetArrayFromImage(registered_rfp)
	registered_gfp_np = itk.GetArrayFromImage(registered_gfp)
	
	z_size = registered_rfp_np.shape[0]
	output_stack = np.zeros((z_size, 2, 200, 500), dtype=np.uint16)
	output_stack[:, 0] = np.clip(registered_gfp_np, 0, 4095).astype(np.uint16)
	output_stack[:, 1] = np.clip(registered_rfp_np, 0, 4095).astype(np.uint16)
	
	return output_stack, transform_params


def register_test(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack):
	"""
	Full multi-resolution registration pipeline.
	"""
	fixed_rfp = fixed_stack[:, 1].copy().astype(np.float32)
	moving_gfp = moving_stack[:, 0].copy().astype(np.float32)
	moving_rfp = moving_stack[:, 1].copy().astype(np.float32)
	
	ImageType = itk.Image[itk.F, 3]
	MaskType = itk.Image[itk.UC, 3]
	
	fixed_image = itk.GetImageFromArray(fixed_rfp).astype(ImageType)
	moving_image = itk.GetImageFromArray(moving_rfp).astype(ImageType)
	fixed_mask = itk.GetImageFromArray(fixed_mask_stack.astype(np.uint8)).astype(MaskType)
	moving_mask = itk.GetImageFromArray(moving_mask_stack.astype(np.uint8)).astype(MaskType)
	
	parameter_object = itk.ParameterObject.New()
	
	# Rigid
	rigid_map = parameter_object.GetDefaultParameterMap('rigid', 3)
	rigid_map['MaximumNumberOfIterations'] = ['512']
	rigid_map['NumberOfResolutions'] = ['4']
	rigid_map['NumberOfSpatialSamples'] = ['4096']
	parameter_object.AddParameterMap(rigid_map)
	
	# Affine
	affine_map = parameter_object.GetDefaultParameterMap('affine', 3)
	affine_map['MaximumNumberOfIterations'] = ['512']
	affine_map['NumberOfResolutions'] = ['3']
	affine_map['NumberOfSpatialSamples'] = ['4096']
	parameter_object.AddParameterMap(affine_map)
	
	# Multi-resolution B-splines
	for grid_spacing in [64, 32, 16]:
		bspline_map = parameter_object.GetDefaultParameterMap('bspline', 3, grid_spacing)
		bspline_map['MaximumNumberOfIterations'] = ['512']
		bspline_map['NumberOfResolutions'] = ['3']
		bspline_map['NumberOfSpatialSamples'] = ['4096']
		
		# Add regularization
		bspline_map['Metric'] = ['AdvancedMattesMutualInformation', 'TransformBendingEnergyPenalty']
		bspline_map['Metric0Weight'] = ['1.0']
		bspline_map['Metric1Weight'] = ['0.1']
		
		parameter_object.AddParameterMap(bspline_map)
	
	registered_rfp, transform_params = itk.elastix_registration_method(
		fixed_image, moving_image, parameter_object,
		fixed_mask=fixed_mask, moving_mask=moving_mask,
		log_to_console=True
	)
	
	moving_gfp_image = itk.GetImageFromArray(moving_gfp).astype(ImageType)
	registered_gfp = itk.transformix_filter(moving_gfp_image, transform_params)
	
	registered_rfp_np = itk.GetArrayFromImage(registered_rfp)
	registered_gfp_np = itk.GetArrayFromImage(registered_gfp)
	
	z_size = registered_rfp_np.shape[0]
	output_stack = np.zeros((z_size, 2, 200, 500), dtype=np.uint16)
	output_stack[:, 0] = np.clip(registered_gfp_np, 0, 4095).astype(np.uint16)
	output_stack[:, 1] = np.clip(registered_rfp_np, 0, 4095).astype(np.uint16)
	
	return output_stack, transform_params


def register_without_masks(fixed_stack, moving_stack):
	"""
	Registration without masks - use this if masks are causing issues.
	"""
	fixed_rfp = fixed_stack[:, 1].copy().astype(np.float32)
	moving_gfp = moving_stack[:, 0].copy().astype(np.float32)
	moving_rfp = moving_stack[:, 1].copy().astype(np.float32)
	
	ImageType = itk.Image[itk.F, 3]
	
	fixed_image = itk.GetImageFromArray(fixed_rfp).astype(ImageType)
	moving_image = itk.GetImageFromArray(moving_rfp).astype(ImageType)
	
	parameter_object = itk.ParameterObject.New()
	
	default_rigid = parameter_object.GetDefaultParameterMap('rigid', 3)
	parameter_object.AddParameterMap(default_rigid)
	
	default_affine = parameter_object.GetDefaultParameterMap('affine', 3)
	parameter_object.AddParameterMap(default_affine)
	
	default_bspline = parameter_object.GetDefaultParameterMap('bspline', 3, 32)
	parameter_object.AddParameterMap(default_bspline)
	
	print("Registration without masks...")
	registered_rfp, transform_params = itk.elastix_registration_method(
		fixed_image, moving_image, parameter_object,
		log_to_console=True
	)
	
	moving_gfp_image = itk.GetImageFromArray(moving_gfp).astype(ImageType)
	registered_gfp = itk.transformix_filter(moving_gfp_image, transform_params)
	
	registered_rfp_np = itk.GetArrayFromImage(registered_rfp)
	registered_gfp_np = itk.GetArrayFromImage(registered_gfp)
	
	z_size = registered_rfp_np.shape[0]
	output_stack = np.zeros((z_size, 2, 200, 500), dtype=np.uint16)
	output_stack[:, 0] = np.clip(registered_gfp_np, 0, 4095).astype(np.uint16)
	output_stack[:, 1] = np.clip(registered_rfp_np, 0, 4095).astype(np.uint16)
	
	return output_stack, transform_params


def register_index(input_dir, index, zoom=1, preset=None, threads=None):
	"""Register volume ``index`` of a dataset to its fixed frame and write the outputs.

	Reads ``warped/<index>.tif``, ``masks/<index>.tif``, ``fixed_XXXX.tif`` and
	``fixed_mask_XXXX.tif``; writes ``registered_elastix[_zoomN]/<index>.tif`` and
	``registered_elastix[_zoomN]_masks/<index>.tif`` (the moving worm mask carried through the
	same transform, (Z, Y, X) uint8).

	Args:
	    preset: elastix preset (see ``registration/README.md``); None = ``$G5HT_REG_PRESET`` or
	        ``auto`` = the dataset's benchmark selection, or ``baseline`` (the original
	        ``register()`` recipe at the physical voxel size (0.36, 0.36, 1.08) um,
	        ``g5ht_common/imaging.py``) if the dataset has not been benchmarked.
	        ``baseline_unit`` = the original unit-spacing ``register()``. The preset used is
	        recorded in each output TIFF (:func:`read_registered_preset`), which
	        ``wholistic_g5ht.py --preset auto`` checks against the benchmark.
	    threads: elastix/ITK threads (None = ``$SLURM_CPUS_PER_TASK`` or 4).
	"""
	index, zoom = int(index), int(zoom)
	if zoom != 1:
		registered_pth = os.path.join(input_dir,f'registered_elastix_zoom{zoom}')
	else:
		registered_pth = os.path.join(input_dir,'registered_elastix')
	# registered_pth = os.path.join(input_dir,'registered')
	warped_pth = os.path.join(input_dir,'warped')

	os.makedirs(registered_pth, exist_ok=True)
	output_path = os.path.join(registered_pth,f'{index:04d}.tif')
	# if os.path.isfile(output_path):
	# 	raise FileExistsError(f'Stack {index} already registered!')

	#load stacks
	moving_path = os.path.join(warped_pth,f'{index:04d}.tif')
	moving_stack = tifffile.imread(moving_path).astype(np.float32)
	moving_stack = ndi.zoom(moving_stack, zoom=(zoom, 1, 1, 1))
	
	# load fixed stack, fixed filename will be `fixed_xxxx.tif`
	# just look for the file that starts with 'fixed_' and has a 4 digit number after
	fixed_fn = glob.glob(os.path.join(input_dir, 'fixed_[0-9][0-9][0-9][0-9]*.tif'))[0]
	fixed_pth = os.path.join(input_dir, fixed_fn)
	fixed_stack = tifffile.imread(fixed_pth).astype(np.float32)
	fixed_stack = ndi.zoom(fixed_stack, zoom=(zoom, 1, 1, 1))

	fixed_mask_fn = glob.glob(os.path.join(input_dir, 'fixed_mask_[0-9][0-9][0-9][0-9]*.tif'))[0]
	fixed_mask_pth = os.path.join(input_dir, fixed_mask_fn)
	fixed_mask = tifffile.imread(fixed_mask_pth)
	fixed_mask_stack = np.stack([fixed_mask] * fixed_stack.shape[0])

	moving_mask_path = os.path.join(input_dir, 'masks', f'{index:04d}.tif')
	moving_mask = tifffile.imread(moving_mask_path)
	moving_mask_stack = np.stack([moving_mask] * fixed_stack.shape[0])
	
	#register and save
	# print('Begin registration')
	# Preset: 4th CLI arg or $G5HT_REG_PRESET; default 'auto' (below), or 'baseline' without a benchmark:
	#   baseline       register()'s recipe at the physical voxel size
	#   baseline_unit  the original unit-spacing register() (legacy reference)
	#   <preset>       a preset from registration/elastix_presets.py, e.g. ncc_g6_be10
	#   <p1>><p2>...   per-frame fallback chain (next preset if a result folds / does not improve)
	#   auto           the dataset's benchmark selection (registration_evaluation_outputs/<dataset>/selected_preset.json)
	preset = preset or os.environ.get('G5HT_REG_PRESET', 'auto')
	if preset == 'auto':
		from registration.adaptive import load_selected_preset
		preset = load_selected_preset(input_dir)
	from registration.data import DEFAULT_SPACING_XYZ
	from registration.elastix_register import register_volume
	from registration.adaptive import register_with_fallback
	# Physical voxel size (0.36, 0.36, 1.08) um from g5ht_common/imaging.py; ndi.zoom'd z shrinks dz.
	spacing = (DEFAULT_SPACING_XYZ[0], DEFAULT_SPACING_XYZ[1], DEFAULT_SPACING_XYZ[2] / zoom)
	if zoom != 1 and '_iso' in preset:
		raise ValueError(f'{preset!r} already upsamples z; use zoom 1')
	if '>' in preset:
		res, attempts = register_with_fallback(fixed_stack, moving_stack, fixed_mask, moving_mask, preset.split('>'),
											   spacing_xyz=spacing, threads=threads)
		print(f'volume {index}: ' + ', '.join(f"{a['preset']}={'ok' if a['accepted'] else 'rejected'}" for a in attempts))
	else:
		res = register_volume(fixed_stack, moving_stack, fixed_mask, moving_mask, preset, spacing_xyz=spacing,
							  diagnostics=False, threads=threads)
	output_stack = res.registered.astype(np.uint16)
	# The moving worm mask in the fixed frame (same transform, nearest neighbour), for WHOLISTIC
	# --moving-mask warped and for mask-obedience QC.
	if res.moving_mask_reg is not None:
		mask_dir = registered_pth + '_masks'
		os.makedirs(mask_dir, exist_ok=True)
		tifffile.imwrite(os.path.join(mask_dir, f'{index:04d}.tif'), res.moving_mask_reg.astype(np.uint8),
						 compression='zlib')
	# output_stack, transform_params = register_test(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack)
	# output_stack, transform_params = register_munib(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack)
	# output_stack, transform_params = register_simple(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack)
	# output_stack, transform_params = register_fast(fixed_stack, fixed_mask_stack, moving_stack, moving_mask_stack)
	# output_stack, transform_params = register_without_masks(fixed_stack, moving_stack)

	# Record the preset (as given, e.g. a chain 'p1>p2') so WHOLISTIC can check it refines the benchmarked input.
	tifffile.imwrite(output_path, output_stack, imagej=True, metadata={'Info': json.dumps({PRESET_KEY: preset})})
	# print(f'Registered stack {index}!')



PRESET_KEY = 'g5ht_reg_preset'


def read_registered_preset(path):
	"""The elastix preset recorded in a ``registered_elastix/<i>.tif`` by :func:`register_index`, or None
	(volumes written before presets were recorded)."""
	with tifffile.TiffFile(path) as t:
		info = (t.imagej_metadata or {}).get('Info')
	try:
		return json.loads(info).get(PRESET_KEY) if info else None
	except ValueError:
		return None


def _worker(args):
	"""Process-pool task: register one volume; returns (index, error message or None, seconds)."""
	input_dir, index, zoom, preset, threads = args
	t0 = time.time()
	try:
		register_index(input_dir, index, zoom, preset, threads)
		return index, None, time.time() - t0
	except Exception as e:  # one bad volume must not stop the others
		return index, f'{type(e).__name__}: {e}', time.time() - t0


def register_many(input_dir, indices, zoom=1, preset=None, workers=None, threads=None):
	"""Register many volumes of one dataset in parallel (the fast path for whole recordings).

	elastix scales poorly with threads, so throughput is much higher with several volumes in
	flight, each using a few threads, than with one volume using every core. The default splits
	``$SLURM_CPUS_PER_TASK`` (or ``os.cpu_count()``) into ``workers`` processes of ``threads``
	threads each, ``threads`` = ``$G5HT_REG_THREADS`` or 4.

	``preset='auto'`` is resolved once here. Returns the list of indices that failed.
	"""
	from concurrent.futures import ProcessPoolExecutor
	import multiprocessing as mp

	indices = [int(i) for i in indices]
	if not indices:
		return []
	preset = preset or os.environ.get('G5HT_REG_PRESET', 'auto')
	if preset == 'auto':
		from registration.adaptive import load_selected_preset
		preset = load_selected_preset(input_dir)
	total = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 4))
	threads = int(threads or os.environ.get('G5HT_REG_THREADS', 4))
	workers = max(1, min(int(workers or total // threads), len(indices)))
	print(f'[register_many] {len(indices)} volume(s), preset {preset!r}, {workers} worker(s) x {threads} thread(s)',
		  flush=True)
	t0, failed = time.time(), []
	jobs = [(input_dir, i, zoom, preset, threads) for i in indices]
	# spawn: never fork a process that has already initialized ITK's thread pool
	with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as ex:
		for n, (i, err, dt) in enumerate(ex.map(_worker, jobs), 1):
			if err:
				failed.append(i)
				print(f'  volume {i}: FAILED {err}', flush=True)
			elif n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
				el = time.time() - t0
				print(f'  {n}/{len(jobs)} done ({dt:.0f} s for volume {i}; {el / n:.1f} s/volume wall, '
					  f'ETA {el / n * (len(jobs) - n) / 60:.0f} min)', flush=True)
	print(f'[register_many] done in {(time.time() - t0) / 60:.1f} min; {len(failed)} failed', flush=True)
	return failed


def main():
	"""CLI: ``python reg.py <dataset_dir> <volume_index> <zoom> [preset]`` registers one volume
	(see :func:`register_index`); use :func:`register_many` / ``parbatch/launch_register.py`` for
	whole recordings."""
	register_index(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)


if __name__ == "__main__":
	main()
