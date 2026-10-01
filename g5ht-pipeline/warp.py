"""warp.py

=========================================================================================
Overview
=========================================================================================
This script is used to "straighten out" curved objects in 2D or 3D image stacks. 

Imagine taking a picture of a curved snake, and wanting to warp the image so the snake 
looks perfectly straight like a ruler. To do this, the script takes a series of points 
(a spline) that trace the center "backbone" of the curved object, and uses that backbone 
to stretch and bend the surrounding pixels into a neat, rectangular grid.

It processes multi-channel TIFF image stacks and binary masks, utilizing parallel 
processing to speed up the warping of individual image slices.

=========================================================================================
Key Terminology
=========================================================================================
Before reading the algorithm, it helps to understand a few geometric concepts used here:

* Spline: A smooth mathematical curve drawn through a set of target points. Here, it 
  represents the "centerline" or "backbone" of the curved object we want to straighten.
* Coordinates (Source vs. Destination): 
    - Source Coordinates: The perfectly straight, rectangular output grid we *want* to create (e.g., a 500x200 pixel box).
    - Destination Coordinates: The actual, curved pixel locations in the original raw image.
* Local Coordinate Frame: A mini, temporary X-Y axis attached to a specific point along 
  the spline. 
    - The "Forward" direction (Tangent) points along the flow of the curve.
    - The "Sideways" direction (Normal) points strictly perpendicular to the curve.
* Piecewise Affine Transformation: A method of warping an image. Instead of finding one 
  complex math equation to bend the whole image, it breaks the image into a mesh of tiny 
  triangles. It then stretches, squishes, and rotates each individual triangle to fit the 
  new straight shape.

=========================================================================================
How the Warping Algorithm Actually Works
=========================================================================================
1. Define the Backbone (splprep):
   The code reads a set of coordinates (spline_data) that trace the object. It fits a 
   continuous, smooth mathematical curve (B-spline) to these points.

2. Sample the Curve (get_pts):
   The algorithm walks along this curve from head to tail. At regular intervals, it stops 
   and calculates its exact "Local Frame" (which way is forward, which way is sideways).

3. Build the Ribs (get_pts):
   At each stop along the curve, it maps out a line of points perpendicular to the curve 
   (like ribs branching off a spine). These curved "ribs" map exactly to the vertical 
   columns of our target straight image.

4. Map Straight to Curved (initialize_tform):
   A rigid, straight rectangular grid is generated (`src`). The algorithm pairs every point 
   on this straight grid with the corresponding point on the curved "ribs" (`pts`). 

5. Estimate and Apply the Warp (initialize_tform & slice_warp):
   Using those paired points, `skimage` calculates the Piecewise Affine Transform. 
   Finally, the script goes through the original TIF image stack layer by layer. For every 
   pixel in our new, straight output image, it looks at the Transform to ask: "Which pixel 
   from the original curved image goes here?" and copies that pixel value over.

=========================================================================================
I/O
=========================================================================================

Dependencies in the <output_directory>:
    - oriented.json: Dictionary containing lists of (x,y) spline points for each index.
    - bleach_corrected/<index>.tif: The raw 3D image stack to be warped.
    - dilated.tif: The mask stack associated with the images.
    
Outputs (saved to <output_directory>):
    - warped/<index>.tif: The straightened image stack.
    - masks/<index>.tif: The straightened mask.
"""


import numpy as np
from skimage import transform
from scipy.interpolate import splprep, splev
import tifffile
import json
import sys
import os
from joblib import Parallel, delayed

def get_length(tck):
    """Return the arc length of a 2D parametric spline.

    Args:
        tck: B-spline representation from ``scipy.interpolate.splprep``.

    Returns:
        float: length in pixels, sampled at 100 points over u in [0, 1].
    """
    u_fine = np.linspace(0, 1, 100)
    x_fine, y_fine = splev(u_fine, tck)
    dx, dy = np.diff(x_fine), np.diff(y_fine)
    return np.sum(np.sqrt(dx ** 2 + dy ** 2))

def get_pts(tck, ts, interval=10, r=100):
    """Sample points on lines perpendicular to a spline (the straightening grid).

    Args:
        tck: B-spline representation from ``splprep``.
        ts (array-like): spline parameters at which to place perpendicular lines.
        interval (int): spacing (px) between samples along each perpendicular.
        r (int): half-length (px) of each perpendicular.

    Returns:
        np.ndarray: (len(ts) * n_perp, 2) array of (row, col) source points.
    """
    dxdt, dydt = splev(ts, tck, der=1)
    x, y = splev(ts, tck, der=0)
    out = []
    for i in range(len(ts)):
        norm = np.sqrt(dydt[i] ** 2 + dxdt[i] ** 2)
        dx, dy = dxdt[i] / norm, dydt[i] / norm
        for j in np.arange(-r, r + interval, interval):
            pt = (x[i] + dy * j, y[i] -dx * j)
            out.append((pt[1], pt[0]))
    moving_pts = np.array(out)
    return moving_pts

def initialize_tform(spline_data, nose_len=100, body_len=400):
    """Build the piecewise-affine transform that straightens the worm along its spline.

    Args:
        spline_data (np.ndarray): (N, 2) oriented centerline points, nose first. If empty, a
            straight horizontal line is used.
        nose_len (int): pixels to extend the grid anterior to the first spline point.
        body_len (int): pixels to extend the grid posterior to the first spline point.

    Returns:
        skimage.transform.PiecewiseAffineTransform: maps the (200, 500) straightened frame
        to the original image.
    """
    # print(spline_data)
    if len(spline_data) == 0:
        # generate a (279,2) numpy array of points in a straight line
        spline_data = np.array([[250 + i, 250] for i in range(-nose_len, body_len + 1)])
    # print(spline_data.shape)
    tck, u = splprep(spline_data.T) # build a spline representation of the curve
    l = get_length(tck) # get the length of the spline
    t_min = -nose_len / l
    t_max = body_len / l
    u_plot = np.linspace(t_min, t_max, 51)
    pts = get_pts(tck, u_plot)
    src_cols = np.linspace(0, 500, 51)
    src_rows = np.linspace(0, 200, 21)
    src_rows, src_cols = np.meshgrid(src_rows, src_cols)
    src = np.dstack([src_cols.flat, src_rows.flat])[0]
    tform = transform.PiecewiseAffineTransform()
    tform.estimate(src, pts)
    return tform

def mask_warp(mask, tform):
    """Warp a 2D mask into the straightened (200, 500) frame with nearest-neighbour sampling.

    Args:
        mask (np.ndarray): (H, W) mask in the original image frame.
        tform: transform returned by :func:`initialize_tform`.

    Returns:
        np.ndarray: (200, 500) warped mask.
    """
    return transform.warp(mask, tform, output_shape=(200, 500), order=0)

# load spline pts and initialize transform
def main():
    """CLI step 9 (warp): straighten one volume using its oriented spline.

    Usage: ``python warp.py <out_dir> <volume_index>``. Reads ``oriented.json``, ``dilated.tif``
    and ``bleach_corrected/<index>.tif``; writes ``warped/<index>.tif`` and ``masks/<index>.tif``.
    """
    out_dir, index = sys.argv[1], int(sys.argv[2])
    with open(os.path.join(out_dir , 'oriented.json'), 'r') as f:
        spline_dict = json.load(f)
    spline_dict = {int(k): v for k, v in spline_dict.items()}

    # oriented.json is keyed by volume number (failed volumes are absent). `index`
    # is the volume number we are warping; if it has no spline there is nothing to
    # warp, so skip it rather than grabbing the wrong (positionally-offset) spline.
    if index not in spline_dict:
        print(f"No spline for volume {index}; skipping warp.")
        return

    spline_data = np.array(spline_dict[index])
    tform = initialize_tform(spline_data)
    # print('Done initalizing transform!')

    # dilated.tif is a positional stack ordered by ascending volume number, so map
    # this volume number to its positional index into that stack.
    sorted_vols = sorted(spline_dict.keys())
    pos = sorted_vols.index(index)

    # load stack and warp in parallel
    stack_pth = os.path.join(out_dir,'bleach_corrected',f'{index:04d}.tif')
    try:
        stack = tifffile.imread(stack_pth).astype(np.float32)
    except FileNotFoundError:
        print(f"File not found: {stack_pth}")
        return

    def slice_warp(index):
        frame = stack[index]
        warp = lambda chn_frame: transform.warp(chn_frame, tform, output_shape=(200, 500), preserve_range=True, order=3)
        out = np.array((warp(frame[0]), warp(frame[1])))
        return np.clip(out, 0, 4095).astype(np.uint16)
    # warped = [slice_warp(i) for i in range(len(stack))] % serial
    warped = Parallel(n_jobs=-1)(delayed(slice_warp)(i) for i in range(len(stack)))
    warped = np.array(warped)
    os.makedirs(os.path.join(out_dir, 'warped'), exist_ok=True)
    warped_tif_fn =  os.path.join(out_dir,'warped',f'{index:04d}.tif')
    tifffile.imwrite(warped_tif_fn, warped, imagej=True)
    # print('Done warping stack!')

    # load mask and warp
    dilated = tifffile.imread(os.path.join(out_dir, 'dilated.tif'))
    mask = dilated[pos]
    warped_mask = transform.warp(mask, tform, output_shape=(200, 500), order=0)
    os.makedirs(os.path.join(out_dir, 'masks'), exist_ok=True)
    tifffile.imwrite(os.path.join(out_dir, 'masks', f'{index:04d}.tif'), warped_mask)
    # print('Done warping mask!')
