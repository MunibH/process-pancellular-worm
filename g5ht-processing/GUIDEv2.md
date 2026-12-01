# Processing pipeline for pan-cellular grab-5HT & RFP freely moving confocal & NIR recordings

The raw confocal data is stored as `.nd2` and raw NIR data is stored at `.h5` file

This pipeline is written to work with MIT's engaging nodes using SLURM task arrays or single job submissions

The entire pipeline takes ~10-12 hours of compute time. Stage 1 ~4 hours, Stage 2 ~6 hours

You also need ~200GB of storage space per processed recording. You can delete intermediate steps that you feel you won't use (can always regenerate them) if you want to clear some space.

A lot of files are hard to visualize in VScode, terminal, etc, so I have a bunch of bulk transfer commands in `g5ht/data_transfer/transfer_cmds.md` that are useful to copy data to my local pc. I use windows and msys so i'm guessing all the commands work with mac/linux as well, but haven't tested

# 0. Setup

```bash
cd ~/path to process-pancellular-worm/g5ht-processing
uv sync --frozen                         # once; python 3.12 env in .venv
uv run --no-sync g5ht --help             # the command line
uv run --no-sync g5ht slurm list         # steps that can be submitted as Slurm arrays
```

# 1. STAGE1

**Required inputs**: `datasets.txt` (and/or the `.nd2`), `g5ht/g5ht-processing/resources/noise_111125.tif`, `/g5ht/g5ht-processing/models/deeplab_v3p_resnet50_20251109.pth`

Edit `stack_length` variable in `/../g5ht-processing/g5ht_processing/config.py` if not 41. `stack_length` is the number of z-slices acquired per volume.

1. make or edit `datasets.txt`. Store in `<path to>/g5ht/g5ht-processing/datasets.txt`
2. make a new section `# STAGE1`
3. list datasets that need processing (full file path), separated by new lines
   1. e.g. `/orcd/data/flavell/001/g5ht/DATA/20261123/date-20261123_strain-EXg5HT_condition-starvedpatch_worm001.nd2`
4. in terminal, `cd <path to>/g5ht/g5ht-processing`
5. Run stage 1: `uv run --no-sync g5ht slurm stage1`
   1. schedules/runs stage 1 on engaging for all datasets listed in `# STAGE1` by default
   2. takes about 4 hours
   3. performs noise subtraction & shear correction → channel alignment → bleach correction → max intensity projection over Z → focus tracking → MIP segmentation → spline.
   4. view status/log in `<path to>/g5ht/g5ht-processing/slurm/logs/g5ht_stage1_<jobid>.out/err`
   5. view outputs in `path/to/dataset/<dataset>/<output files and directories stored here>`

### STAGE1 OUTPUTS
- `shear_corrected/`: one `.tif` per volume that has been shear corrected
- `channel_aligned/`: one `.tif` per volume. shear corrected and then channel aligned
- `bleach_corrected/`: one `.tif` per volume, shear corrected, channel aligned, rfp channel bleach corrected
  - there are some associated `.pngs` as well
- `mip_bleach_corrected.tif`: a single `.tif` that contains all volumes, both channels, max projected over the z axis
- `mip_bleach_corrected.mp4`: same as the `.tif` but a movie
- `means.png`: mean intensity per volume for both channels
- `z_selection.png`: heatmap showing the movement of the worm in the z-direction over the course of the recording (tracking the brightest z slice over time)
- `label.tif`: segmentation masks. a single `.tif` that contains all volumes. same size as `mip_bleach_corrected.tif` since segmentation is performed on the MIPs
- `spline.json`: coordinates of the spline points per volume, unoriented
- `dilated.tif`: same as `label.tif`, masks dilated


# 2. ANNOTATE NOSE

this is a manual step needed to properly orient the spline

1. Open `<path to>/g5ht/g5ht-processing/notebooks/annotate_nose.ipynb`
2. Add datasets that need orientation to `# ORIENT` in datasets.txt
   1. those that are finished with stage 1
3. run the first cell to annotate nose positions across frames. 
4. label the first frame and every ~50 frames throughout.
5. run the last cell, which runs the orientation step
   1. so you can then immediately re-run the GUI and see if the orientation is constrained enough or if more frames (or specific frames) need to be labeled.
      1. I typically don't try my best to get the orientation right during self-intersections and/or coiling, or stage tracking issue because that data is either already unusable or not going to be registered very well anyway
6. Orientation is run again with quality checks performed in the first step of `# STAGE 2`
   1. takes a couple minutes, so it's off by default in the jupyter notebook

### ANNOTATE NOSE OUTPUTS
- `orient_nose.csv`: lists coordinates for each point labeled to constrain orientation algorithm

# 3. STAGE 2

1. Add oriented datasets to `# STAGE2` of datasets.txt
2. run `uv run --no-sync g5ht slurm stage2`
3. performs orient spline → straighten (warp) → auto-select fixed volume → register

### STAGE 2 OUTPUTS
- `oriented.json`: oriented spline coordinates for each volume (head to tail)
- `warped/`: straightened, rotated, cropped volumes. one `.tif` per volume
- `masks/`: corresponding segmentation masks for volumes in `warped`
- `fixed_NNNN.tif`: the auto-selected or chosen reference volume
- `fixed_mask_NNNN.tif`: the corresponding segmentation mask
- `registered_elastix/`: registered volumes using elastix. one `.tif` per volume
- `registered_elastix_masks/`: the corresponding segmentation masks

# 4. WHOLISTIC

the registration in stage 2 uses elastix. we found that it's good, but there was still room for improvement. using WHOLISTIC on the elastix-registered data to make slight improvements.
Improvements still need to be made for the most anterior and posterior portions of the worm and areas containing ventral and dorsal nerve cords

1. Add registered datasets to `# WHOLISTIC` in datsets.txt
2. run `uv run --no-sync g5ht slurm wholistic`
3. output is in directory `registered_finetuned`

### WHOLISTIC OUTPUTS
- `registered_finetuned/`: registered volumes using wholistic. one `.tif` per volume

---
**The confocal processing steps are now complete. You can optionally generate validation plots & movies, convert the registered_finetuned data to `zarr` arrays, process NIR data, manually label ROIs, and label the encounter frame. See below**
---


# ZARR

convert .tifs into .zarr. easier to work with, quicker load times

1. Add finetuned datasets to `MAKE_ZARR` in datasets.txt
2. `uv run --no-sync g5ht slurm zarr`   

# CREATE VALIDATION PLOTS/MOVIES
1. Add finetuned datasets to `VALIDATE_REGISTRATION` in datasets.txt
2. `uv run --no-sync g5ht slurm validate`

# PROCESS NIR DATA
Required inputs:  `/home/munib/code/g5ht/g5ht-processing/models/worm_segmentation_best_weights_FINETUNED.pt`


1. Add finetuned datasets to `NIR` in datasets.txt
2. `uv run --no-sync g5ht slurm nir`

# MANUALLY LABEL REGIONS OF INTEREST

1. Run `uv run --no-sync g5ht labels export --kind roi --pending`
   1. Creates a .zip file containing the RFP channel for each zslice of the fixed volume for a dataset
   2. gives instructions for how to install the .zip lcoally, and what to do when finished labeling on local computer
2. download the .zip locally
3. Use `labelme` to manually annotate ROIs
4. the nerve ring is always good to annotate. 
   1. others that could be interesting are:
      1. procorpus
      2. metacorpus
      3. isthmus
      4. grinder
      5. ventral nerve cord if you can see it
      6. dorsal nerve cord if you can see it
   2. note that the nerve ring is a donut with the isthmus traveling through the inner diameter. make sure to separate the two out when labeling. you can label two different polygons the same ROI
5. zip and move the finished labels back to engaging, then run `uv run --no-sync g5ht labels import --kind roi --src <zip>`
   1. outputs `roi.tif`




# LABEL ENCOUNTER FRAME

**TODO**