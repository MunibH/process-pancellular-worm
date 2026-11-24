I asked claude to write `GUIDE.md`. I then wrote this version that leaves out most details and simply guides you through the pipeline.


# STAGE1

1. make or edit `datasets.txt`. Store in `<path to>/g5ht/g5ht-processing/dataset.txt`
2. make a new section `# STAGE1`
3. list datasets to being processing (full file path)
   1. e.g. /orcd/data/flavell/001/g5ht/DATA/20261123/date-20261123_strain-EXg5HT_condition-starvedpatch_worm001.nd2
4. in terminal, `cd <path to>/g5ht/g5ht-processing`
5. Run stage 1: `uv run --no-sync g5ht slurm stage1`
   1. schedules stage 1 jobs for all datasets listed in `# STAGE1` by default
   2. takes about 5 hours
   3. performs noise subtraction & shear correction → channel alignment → bleach correction → max intensity projection over Z → focus tracking → MIP segmentation → spline.
   4. view status/log in `<path to>/g5ht/g5ht-processing/slurm/logs/g5ht_stage1_<jobid>.out/err`
   5. view outputs in `path/to/dataset/<dataset>/<output files and directories stored here>`
   
# ANNOTATE NOSE

this is a manual step needed to properly orient the spline in the first step of stage2

1. Open `<path to>/g5ht/g5ht-processing/notebooks/annotate_nose.ipynb`
2. Add datasets that need orientation to `# ORIENT` in datasets.txt
3. run the first cell to annotate nose positions across frames. 
4. label the first frame and every ~100-200 frames throughout.
5. Label any frames where the orientation would be difficult to track
   1. post-coiling
   2. keypoint tracking jumped to tail and back to head 
6. run the last cell, which runs the orientation step
   1. so you can then immediately re-run the GUI and see if the orientation is constrained enough or if more frames need to be labeled.
7. Orientation is run again on these constraints in the orient step of `# STAGE 2`

# STAGE 2

1. Add oriented datasets to `# STAGE2` of datasets.txt
2. run `uv run --no-sync g5ht slurm stage2`
3. performs orient spline → straighten (warp) → auto-select fixed volume → register

# WHOLISTIC

the registration in stage 2 uses elastix. we found that it's good, but there was still room for improvement. using WHOLISTIC on the elastix-registered data to make slight improvements

1. Add registered datasets to `# WHOLISTIC` in datsets.txt
2. run `uv run --no-sync g5ht slurm wholistic`
3. output is in directory `registered_finetuned`

# ZARR

convert .tifs into .zarr. easier to work with, quicker load times

1. Add finetuned datasets to `MAKE_ZARR` in datasets.txt
2. `uv run --no-sync g5ht slurm zarr`   

# CREATE VALIDATION PLOTS
1. Add finetuned datasets to `VALIDATE_REGISTRATION` in datasets.txt
2. `uv run --no-sync g5ht slurm validate `

# PROCESS NIR DATA
1. Add finetuned datasets to `MAKE_ZARR` in datasets.txt
2. `uv run --no-sync g5ht slurm nir `

# MANUALLY LABEL REGIONS OF INTEREST

1. Run `uv run --no-sync g5ht labels export --kind roi --pending`
   1. Creates a .zip file containing the RFP channel for each zslice of the fixed volume for a dataset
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

# LABEL ENCOUNTER FRAME

**TODO**