"""Physical imaging constants of the g5ht confocal recordings (single source of truth).

Voxel size (x, y, z) = (0.36, 0.36, 1.08) um: 0.36 um camera pixels in-plane and a 1.08 um
piezo step in z. ``warp.py`` straightens 1 px -> 1 px in-plane, so the straightened
(``warped/``, ``registered_*``) volumes, shape (Z=39, C=2, Y=200, X=500), have the same voxel size.

Do NOT take the pixel size from the ND2 metadata: ``nd2meta.json`` reports
``pixel_microns = 0.7715``, which is wrong for these recordings.

Every registration component (elastix presets, WHOLISTIC ``zRatio``, benchmark metrics and
figures) must read the values below rather than hard-coding them.
"""

XY_PIXEL_UM = 0.36
Z_STEP_UM = 1.08

# (x, y, z) in um -- the order ITK/elastix ``SetSpacing`` expects.
VOXEL_SIZE_XYZ_UM = (XY_PIXEL_UM, XY_PIXEL_UM, Z_STEP_UM)

# Axial / lateral anisotropy dz/dx (= WHOLISTIC ``zRatio``) = 3.0.
Z_RATIO = round(Z_STEP_UM / XY_PIXEL_UM, 6)

# number of axial steps
NUM_Z_STEP = 41 # always takes 41 xy planes, but we trim off either the first 2 or the last 2 depending on when the recording was taken. so 39 xy planes is the final processed output

# volumes per second
FPS = 1/0.533 # fps = volumes per second, easy to just always write fps though
XY_FRAME_RATE = 1/0.013 # takes 13ms to image an xy plane and step to the next frame (8+5, respectively)
